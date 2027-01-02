#!/usr/bin/env python3
"""Train and evaluate UQ ensembles for a fine-tuned MACE foundation model.

Requires curated, block-split train/validation/test extxyz files. Trains an
independent committee, a warm-snapshot run, a multi-head bootstrap model, and
optionally the frozen-body multi-head committee (MHC) of Beck et al.
(arXiv:2508.09907) plus a frozen-body point estimate, then reports DFT test
errors and uncertainty-ranking metrics.

``committee-reinit`` is the committee with each member's readout re-initialised
from its own seed instead of copied from the foundation (body still the
foundation's, same bootstrap draws); it answers whether the shared readout
initialisation is what makes the committee collapse (ADR-0007, 2026-11-29).

``committee-scratch`` (exploratory reference, owner 2026-12-07) trains the
foundation's architecture from random weights, one model per seed on the
committee's bootstrap draws, with ``--scratch-lr`` for ``--scratch-epochs``.

``--first-member-only`` trains, for each committee arm given, only the member
of the one seed passed: the control of ADR-0009 rule 3 (see
``mlpdft.convergence_check``), run with twice the epochs of the arm that failed
the loss screen. That member has the bootstrap draw, name and recipe it has in
the full committee; the manifests record it as the control.

Two single-model baselines share the frozen body: ``shallow-nll`` (K readout
heads trained jointly on the full training set with a Gaussian NLL on forces,
see ``mlpdft.shallow_ensemble``) and ``llpr`` (last-layer prediction rigidity
on the trained ``frozen-probe`` model, see ``mlpdft.llpr``).  Every run writes
``arms_manifest.json`` so the trained models can be reloaded elsewhere.

The MHC arm freezes the atomic-environment descriptors (embedding, interaction
and product blocks) and trains only randomly initialised readout heads on
overlapping subsets of the training set. Select it with ``--arms mhc``; it does
not use the released ``multiheads_finetuning`` replay path.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib
import json
import os
import re
import shutil
import time
import warnings
from collections import defaultdict
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
warnings.filterwarnings("ignore", message=".*TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD.*")
warnings.filterwarnings("ignore", message=".*cuequivariance.*not available.*")

import numpy as np
import torch
from ase import Atoms
from ase.io import read, write
from huggingface_hub import snapshot_download

import mace.cli.run_train as mace_run_train
from mace.calculators.mace import MACECalculator
from mace.cli.run_train import run
from mace.tools import build_default_arg_parser
from mace.tools.checkpoint import CheckpointIO as _CheckpointIO
from mace.tools.scripts_utils import LRScheduler as _LRScheduler
from mace.tools.scripts_utils import remove_pt_head

from mlpdft.config import (
    Mace_TrainerConfig,
    MaceTrainingHyperparams,
    MaceTrainingMetadata,
)
from mlpdft.constants import (
    DATA_DIR,
    ENERGY_KEY,
    MODEL_REGISTRY,
    ENERGY_OFFSET,
    FORCE_KEY,
    OUTPUTS_DIR,
    PREFIX_HF,
    XYZ_DIR,
)
from mlpdft import llpr as llpr_lib
from mlpdft import timing
from mlpdft.convergence_check import mace_epoch_losses, training_check, training_check_text
from mlpdft.snapshot_schedule import SnapshotSchedule, snapshot_schedule
from mlpdft.shallow_ensemble import (
    NLL_VARIANCE_EPS,
    ShallowConfig,
    train_shallow_ensemble,
)
from mlpdft.uq_calibration import resolve_calibration_file

_original_scheduler_init = _LRScheduler.__init__
_original_scheduler_step = _LRScheduler.step


def _patched_scheduler_init(self, optimizer, args):
    if args.scheduler == "CosineAnnealingWarmRestarts":
        self.scheduler = args.scheduler
        self._optimizer_type = args.optimizer
        scheduler_class = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts
        self.lr_scheduler = scheduler_class(
            optimizer=optimizer,
            T_0=getattr(args, "cosine_T_0", 20),
            T_mult=getattr(args, "cosine_T_mult", 1),
            eta_min=getattr(args, "cosine_eta_min", 1e-6),
        )
    else:
        _original_scheduler_init(self, optimizer, args)


def _patched_scheduler_step(self, metrics=None, epoch=None):
    if self.scheduler == "CosineAnnealingWarmRestarts":
        self.lr_scheduler.step(epoch=epoch)
    else:
        _original_scheduler_step(self, metrics=metrics, epoch=epoch)


_LRScheduler.__init__ = _patched_scheduler_init
_LRScheduler.step = _patched_scheduler_step


# --- Checkpoint retention ---------------------------------------------------
# With warm restarts MACE writes a checkpoint at every validation epoch.  Only
# the cycle-end states are needed to build the snapshot ensemble, so skip the
# other writes; the few surviving files are deleted after export.  The active
# set is reset for every run so a snapshot run cannot leak into the next arm.
_ACTIVE_CHECKPOINT_EPOCHS: set[int] | None = None
_original_checkpoint_save = _CheckpointIO.save


def _selective_checkpoint_save(self, checkpoint, epochs, keep_last=False):
    if (
        _ACTIVE_CHECKPOINT_EPOCHS is not None
        and epochs not in _ACTIVE_CHECKPOINT_EPOCHS
    ):
        return
    return _original_checkpoint_save(self, checkpoint, epochs, keep_last)


_CheckpointIO.save = _selective_checkpoint_save


# --- Epoch timing -----------------------------------------------------------
# MACE's ``train`` calls the module-level ``train_one_epoch`` once per epoch.
# Wrapping it prints the training cost of every epoch (validation excluded) as
# a ``[timing]`` line, which the smoke run turns into a projection.
# ``mace.tools`` re-exports the function ``train`` under the submodule's name,
# so the module object has to come from importlib.
_mace_train = importlib.import_module("mace.tools.train")
_TIMING_RUN: str | None = None
_original_train_one_epoch = _mace_train.train_one_epoch


def _checked_train_one_epoch(*args, **kwargs):
    loader = kwargs.get("data_loader")
    samples = len(loader.dataset) if loader is not None and hasattr(loader, "dataset") else None
    penalty = _weight_penalty(kwargs["optimizer"])
    with timing.timed({"kind": "mace_epoch", "run": _TIMING_RUN,
                       "epoch": kwargs.get("epoch"), "samples": samples}):
        result = _original_train_one_epoch(*args, **kwargs)
    if penalty:
        _check_weight_penalty(penalty, Path(kwargs["logger"].path), kwargs["epoch"])
    return result


# --- Weight penalty ---------------------------------------------------------
# MACE's default weight decay (5e-7) assumes a loss of order one. With a force
# weight of 1 and errors of 1 meV/A the loss is 4e-7 and the penalty of a
# foundation model 7e-3, so the optimiser shrank the weights instead of fitting
# the data, in every full fine-tune until 2027-01-01 (ADR-0009). At the minimum
# of loss + penalty the loss exceeds its own minimum by at most the penalty,
# hence the limit as a share of the loss.
PENALTY_SHARE_MAX = 0.01


def _weight_penalty(optimizer) -> float:
    """The optimiser's weight decay as a loss term: half the decay times the squared trained weights."""
    return sum(
        0.5 * group["weight_decay"] * float(parameter.detach().double().pow(2).sum())
        for group in optimizer.param_groups if group.get("weight_decay")
        for parameter in group["params"] if parameter.requires_grad
    )


def _check_weight_penalty(penalty: float, log: Path, epoch: int) -> None:
    """Stop a training whose weight penalty is not small next to its loss.

    The first epoch is judged by its first step, before any update (the loss
    jumps on the steps after it), every later one by its mean.
    """
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    losses = [float(r["loss"]) for r in records if r.get("mode") == "opt" and r["epoch"] == epoch]
    loss = losses[0] if epoch == 0 else sum(losses) / len(losses)
    if not penalty <= PENALTY_SHARE_MAX * loss:
        raise RuntimeError(
            f"the weight penalty ({penalty:.2e}) is {penalty / loss:.3g} times the training loss ({loss:.2e}) "
            f"in epoch {epoch}; the limit is {PENALTY_SHARE_MAX:g}. The optimiser would shrink the weights "
            "instead of fitting the data: pass --weight-decay 0 or a much smaller value (ADR-0009, 2027-01-01)"
        )


_mace_train.train_one_epoch = _checked_train_one_epoch


# --- Frozen-body guards -----------------------------------------------------
# ``--freeze`` and ``--foundation_filter_elements`` are consumed inside MACE's
# ``run_train``.  Wrap the two call sites so a frozen-body run cannot silently
# train the descriptors, and cannot copy the foundation readout into the new
# committee heads (which would make every head start identical).
_original_configure_model = mace_run_train.configure_model
_original_get_params_options = mace_run_train.get_params_options

_DESCRIPTOR_PREFIXES = (
    "node_embedding",
    "interactions",
    "products",
    "radial_embedding",
    "spherical_harmonics",
)


def _check_foundation_and_initial_heads(model, foundation):
    """Verify element-remapped embedding and shape-stable learned descriptor weights."""
    def equal(label, actual, expected):
        expected = expected.detach().to(device=actual.device, dtype=actual.dtype)
        if actual.shape != expected.shape or not torch.allclose(actual.detach(), expected, rtol=1e-6, atol=1e-8):
            raise RuntimeError(f"Frozen-body foundation mismatch: {label}")

    old_numbers = [int(z) for z in foundation.atomic_numbers]
    new_numbers = [int(z) for z in model.atomic_numbers]
    indices = [old_numbers.index(z) for z in new_numbers]
    embed = foundation.node_embedding.linear.weight.detach().reshape(len(old_numbers), -1)
    embed = embed[indices].flatten() / (len(old_numbers) / len(new_numbers)) ** 0.5
    equal("node_embedding (element-remapped)", model.node_embedding.linear.weight, embed)
    equal("radial basis", model.radial_embedding.bessel_fn.bessel_weights,
          foundation.radial_embedding.bessel_fn.bessel_weights)
    if len(model.interactions) != len(foundation.interactions) or len(model.products) != len(foundation.products):
        raise RuntimeError("Frozen-body foundation layer count mismatch")
    for index, (target, source) in enumerate(zip(model.interactions, foundation.interactions)):
        equal(f"interaction {index} linear_up", target.linear_up.weight, source.linear_up.weight)
        source_params = dict(source.conv_tp_weights.named_parameters())
        for name, param in target.conv_tp_weights.named_parameters():
            if name not in source_params:
                raise RuntimeError(f"Missing foundation interaction parameter: {name}")
            if param.shape == source_params[name].shape:
                equal(f"interaction {index} conv {name}", param, source_params[name])
    for index, (target, source) in enumerate(zip(model.products, foundation.products)):
        equal(f"product {index} linear", target.linear.weight, source.linear.weight)
    if len(model.heads) > 1:
        linear = model.readouts[0].linear.weight.detach()
        n_heads = len(model.heads)
        if linear.numel() % n_heads:
            raise RuntimeError("Cannot verify initial head readout layout")
        weights = linear.reshape(-1, n_heads)
        if any(torch.equal(weights[:, i], weights[:, j]) for i in range(n_heads) for j in range(i)):
            raise RuntimeError("Frozen-body heads have identical initial linear readout weights")
        print("[uq_compare] element-mapped foundation weights and distinct initial head readouts verified")


def _readout_fingerprint(model) -> str:
    """SHA-256 of every readout tensor, to tell members' initial readouts apart."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.readouts.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().to("cpu", torch.float64).contiguous().numpy().tobytes())
    return digest.hexdigest()


def _copied_readout_stages(model, foundation) -> list[int]:
    """Readout stages whose every tensor equals the foundation's (a copied readout)."""
    copied = []
    for index, (target, source) in enumerate(zip(model.readouts, foundation.readouts)):
        source_state = source.state_dict()
        tensors = target.state_dict()
        if tensors and all(
            key in source_state
            and value.shape == source_state[key].shape
            and torch.allclose(value.detach().to("cpu", torch.float64),
                               source_state[key].detach().to("cpu", torch.float64))
            for key, value in tensors.items()
        ):
            copied.append(index)
    return copied


def _check_reinitialised_readout(model, foundation, work_dir: Path, seed: int) -> dict:
    """A committee-reinit member: the foundation body with a random readout.

    MACE copies the foundation readout only when ``foundation_filter_elements``
    is true (``load_foundations_elements(load_readout=...)``); with it false the
    readout keeps the random weights drawn after ``set_seeds(seed)``, and the
    body and the scale/shift are still copied. Checked here, and the readout's
    fingerprint is written so the runner can check that members differ.
    """
    if foundation is None:
        raise RuntimeError("committee-reinit: no foundation model reached configure_model")
    _check_foundation_and_initial_heads(model, foundation)  # the body is the foundation's
    if len(model.readouts) != len(foundation.readouts):
        raise RuntimeError("committee-reinit: model and foundation readout stacks differ")
    copied = _copied_readout_stages(model, foundation)
    if copied:
        raise RuntimeError(f"committee-reinit: readout stage(s) {copied} were copied from the foundation")
    record = {"seed": int(seed), "readout_sha256": _readout_fingerprint(model),
              "foundation_readout_sha256": _readout_fingerprint(foundation)}
    (work_dir / "initial_readout.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[uq_compare] committee-reinit: foundation body, random readout from seed {seed} "
          f"({record['readout_sha256'][:12]})")
    return record


def _load_force_first_readout(model, phase1_path: Path, work_dir: Path) -> dict:
    """committee-forcefirst: start the full fine-tune from the phase-1 model.

    Phase 1 trained this member's random readout on the frozen foundation body
    with forces only (the frozen-probe recipe). Its readout and scale/shift are
    copied into the freshly configured model, and every other tensor must
    already match, since the body is the foundation's in both. The fine-tune
    therefore starts from exactly the phase-1 model.

    The Agnesi distance transform's fixed buffers are copied too. MACE's
    ``load_foundations_elements`` leaves them at the defaults of the installed
    ASE, while the frozen-body path copies the foundation's. The two
    covalent-radii tables differ only for Z = 97-118 (0.2 against 2.0 A), so Li
    and F distances are unaffected; copying keeps the start exactly phase 1
    (smoke run 2026-12-05).
    """
    source = torch.load(str(phase1_path), map_location="cpu", weights_only=False)
    target_state, source_state = model.state_dict(), source.state_dict()
    if set(target_state) != set(source_state):
        raise RuntimeError(
            "committee-forcefirst: phase-1 model has different tensors: "
            f"{sorted(set(target_state) ^ set(source_state))[:5]}"
        )
    copied = []
    with torch.no_grad():
        for key, value in target_state.items():
            other = source_state[key].to(device=value.device, dtype=value.dtype)
            if other.shape != value.shape:
                raise RuntimeError(f"committee-forcefirst: {key} shape {tuple(other.shape)} vs {tuple(value.shape)}")
            if key.startswith(("readouts.", "scale_shift.", "radial_embedding.distance_transform.")):
                value.copy_(other)
                copied.append(key)
            elif value.is_floating_point():
                if not torch.allclose(value, other, rtol=1e-5, atol=1e-7):
                    raise RuntimeError(f"committee-forcefirst: {key} differs from the phase-1 model")
            elif not torch.equal(value, other):
                raise RuntimeError(f"committee-forcefirst: {key} differs from the phase-1 model")
    if not any(key.startswith("readouts.") for key in copied):
        raise RuntimeError("committee-forcefirst: no readout tensor copied from the phase-1 model")
    record = {"phase1_model": str(phase1_path), "copied": copied,
              "readout_sha256": _readout_fingerprint(model)}
    (work_dir / "force_first_readout.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[uq_compare] committee-forcefirst: readout and scale/shift from the force-only phase 1 "
          f"({record['readout_sha256'][:12]}); every other tensor matches it")
    return record


# --- committee-scratch: the foundation's architecture, no foundation weights ----
# Exploratory reference (owner, 2026-12-07): MACE models, one per seed, trained from
# random initialisation on the committee's bootstrap draws. Every architectural
# hyperparameter comes from the foundation checkpoint; the element list, the
# average neighbour count and the scale come from the member's own training
# data, as in a from-scratch MACE run (``--model MACE``: per-atom scale from the
# RMS force, shift 0), and the E0s are the committee's.

# Values of the foundation config that a from-scratch model takes from its own
# training data (or that do not describe the architecture).
_DATA_DEPENDENT_CONFIG = (
    "atomic_energies", "atomic_numbers", "num_elements", "avg_num_neighbors",
    "atomic_inter_scale", "atomic_inter_shift", "heads", "cueq_config",
)


def _class_name(value) -> str | None:
    if value is None:
        return None
    return value.__name__ if isinstance(value, type) else type(value).__name__


def _gate_name(gate) -> str:
    from mace import modules

    for name, function in modules.gate_dict.items():
        if function is gate or (gate is None and function is None):
            return name
    raise RuntimeError(f"committee-scratch: unknown gate {gate!r} in the foundation model")


def _architecture_signature(model) -> dict[str, Any]:
    """Architecture of a ScaleShiftMACE as plain values, without data-dependent entries."""
    from mace.tools.scripts_utils import extract_config_mace_model

    config = extract_config_mace_model(model)
    if "error" in config:
        raise RuntimeError(f"committee-scratch: {config['error']}")
    signature: dict[str, Any] = {"model_class": type(model).__name__}
    for key, value in sorted(config.items()):
        if key in _DATA_DEPENDENT_CONFIG:
            continue
        if key == "gate":
            value = _gate_name(value)
        elif isinstance(value, type):
            value = value.__name__
        elif key in ("hidden_irreps", "edge_irreps", "MLP_irreps") and value is not None:
            value = str(value)
        elif isinstance(value, (list, tuple)):
            value = [int(v) for v in value]
        elif isinstance(value, (bool, np.bool_)):
            value = bool(value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            value = float(value) if isinstance(value, (float, np.floating)) else int(value)
        signature[key] = value
    # extract_config_mace_model names only the first and last blocks.
    signature["interaction_classes"] = [_class_name(block) for block in model.interactions]
    signature["readout_classes"] = [_class_name(block) for block in model.readouts]
    signature["product_count"] = len(model.products)
    return signature


def _foundation_architecture(foundation) -> dict[str, Any]:
    """MACE command-line options that rebuild the foundation's architecture.

    Covers every option ``configure_model`` reads to build a from-scratch
    ``ScaleShiftMACE``; ``_check_scratch_model`` then compares the built
    model's full signature with the foundation's, so an option missed here
    fails loudly instead of changing the architecture.
    """
    from e3nn import o3

    signature = _architecture_signature(foundation)
    hidden = o3.Irreps(signature["hidden_irreps"])
    channels = {irrep.mul for irrep in hidden}
    if len(channels) != 1:
        raise RuntimeError(f"committee-scratch: hidden irreps {hidden} have unequal channel counts")
    interactions = signature["interaction_classes"]
    if len(set(interactions[1:])) > 1:
        raise RuntimeError(f"committee-scratch: MACE builds one class for layers 2+, got {interactions}")
    # MACE's from-scratch ``--model MACE`` path replaces any other first block.
    if interactions[0] not in ("RealAgnosticInteractionBlock", "RealAgnosticDensityInteractionBlock"):
        raise RuntimeError(f"committee-scratch: first interaction {interactions[0]} cannot be built from scratch")
    defaults = {"readout_cls": "NonLinearReadoutBlock", "use_edge_irreps_first": False}
    for key, expected in defaults.items():  # not MACE options: the model's defaults must match
        if signature.get(key, expected) != expected:
            raise RuntimeError(f"committee-scratch: foundation {key}={signature[key]!r} has no MACE option")
    return {
        "model": "MACE",
        "r_max": float(signature["r_max"]),
        "radial_type": signature["radial_type"],
        "num_radial_basis": int(signature["num_bessel"]),
        "num_cutoff_basis": int(signature["num_polynomial_cutoff"]),
        "distance_transform": signature["distance_transform"] or "None",
        "pair_repulsion": bool(signature["pair_repulsion"]),
        "apply_cutoff": bool(signature["apply_cutoff"]),
        "max_ell": int(signature["max_ell"]),
        "num_interactions": int(signature["num_interactions"]),
        "interaction_first": signature["interaction_cls_first"],
        "interaction": signature["interaction_cls"],
        "hidden_irreps": str(hidden),
        "num_channels": channels.pop(),
        "max_L": hidden.lmax,
        "edge_irreps": signature["edge_irreps"],
        "correlation": int(signature["correlation"]),
        "MLP_irreps": signature["MLP_irreps"],
        "radial_MLP": str(list(signature["radial_MLP"])),
        "gate": signature["gate"],
        "use_reduced_cg": bool(signature["use_reduced_cg"]),
        "use_so3": bool(signature["use_so3"]),
        "use_agnostic_product": bool(signature["use_agnostic_product"]),
        "use_last_readout_only": bool(signature["use_last_readout_only"]),
        "use_embedding_readout": bool(signature["use_embedding_readout"]),
        "embedding_specs": signature["embedding_specs"],
    }


def _apply_scratch_architecture(mace_args, architecture: dict[str, Any]) -> None:
    """Point a MACE run at a from-scratch model of the given architecture."""
    for key, value in architecture.items():
        if key == "hidden_irreps":
            continue  # check_args rebuilds it from num_channels and max_L
        setattr(mace_args, key, value)
    mace_args.hidden_irreps = None
    mace_args.foundation_model = None
    mace_args.foundation_model_elements = False
    mace_args.multiheads_finetuning = False


def _parameter_fingerprint(model) -> str:
    """SHA-256 of every learnable tensor, to tell members' initial weights apart."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(tensor.detach().to("cpu", torch.float64).contiguous().numpy().tobytes())
    return digest.hexdigest()


def _same_values(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Equal up to a positive scale (a copied tensor, possibly rescaled as MACE does
    for the element embedding), or both identically zero."""
    a = left.detach().to("cpu", torch.float64).flatten()
    b = right.detach().to("cpu", torch.float64).flatten()
    if a.shape != b.shape:
        return False
    if a.numel() == 1:  # a scale says nothing about a single number
        return bool(torch.allclose(a, b, rtol=1e-6, atol=0.0))
    na, nb = a.norm(), b.norm()
    if na == 0 or nb == 0:
        return bool(na == 0 and nb == 0)
    return bool(torch.dot(a, b) / (na * nb) > 1 - 1e-6)


def _foundation_matches(model, foundation) -> tuple[list[str], int]:
    """Learnable tensors of ``model`` that equal the foundation's, and how many were compared.

    Element-dependent tensors (embedding, per-element contraction weights) are
    compared on the foundation's rows for the model's elements. A tensor that
    cannot be lined up with the foundation's is an error, so every learnable
    tensor is checked.
    """
    old = [int(z) for z in foundation.atomic_numbers]
    new = [int(z) for z in model.atomic_numbers]
    missing = sorted(set(new) - set(old))
    if missing:
        raise RuntimeError(f"committee-scratch: elements {missing} are not in the foundation")
    rows = torch.tensor([old.index(z) for z in new])
    reference = dict(foundation.named_parameters())
    matches, compared, unmatched = [], 0, []
    for name, tensor in model.named_parameters():
        source = reference.get(name)
        if source is None:
            unmatched.append(name)
            continue
        if tensor.numel() == 0:
            continue
        if source.shape != tensor.shape:
            if source.shape[:1] == (len(old),) and tensor.shape == (len(new), *source.shape[1:]):
                source = source.detach()[rows]
            elif source.numel() % len(old) == 0 and source.numel() // len(old) * len(new) == tensor.numel():
                source = source.detach().reshape(len(old), -1)[rows].reshape(tensor.shape)
            else:
                unmatched.append(name)
                continue
        compared += 1
        if _same_values(tensor, source):
            matches.append(name)
    if unmatched:
        raise RuntimeError(f"committee-scratch: tensors without a foundation counterpart: {unmatched[:5]}")
    return matches, compared


def _check_scratch_model(model, foundation, architecture: dict[str, Any], work_dir: Path, seed: int) -> dict:
    """A committee-scratch member before training: the foundation's architecture,
    the data's elements, and no tensor taken from the foundation."""
    expected = _architecture_signature(foundation)
    actual = _architecture_signature(model)
    differ = sorted(key for key in set(expected) | set(actual) if expected.get(key) != actual.get(key))
    if differ:
        raise RuntimeError(
            "committee-scratch: architecture differs from the foundation: "
            + ", ".join(f"{key} {actual.get(key)!r} vs {expected.get(key)!r}" for key in differ)
        )
    matches, compared = _foundation_matches(model, foundation)
    if matches:
        raise RuntimeError(f"committee-scratch: tensors equal to the foundation's: {matches[:5]}")
    scale = model.scale_shift.scale.detach().cpu().flatten().tolist()
    shift = model.scale_shift.shift.detach().cpu().flatten().tolist()
    record = {
        "seed": int(seed),
        "initial_weights_sha256": _parameter_fingerprint(model),
        "foundation_weights_sha256": _parameter_fingerprint(foundation),
        "tensors_compared_with_foundation": compared,
        "tensors_equal_to_foundation": 0,
        "atomic_numbers": [int(z) for z in model.atomic_numbers],
        "atomic_energies": model.atomic_energies_fn.atomic_energies.detach().cpu().flatten().tolist(),
        "avg_num_neighbors": float(model.interactions[0].avg_num_neighbors),
        "scale": scale,
        "shift": shift,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "architecture_signature": actual,
        "architecture_options": architecture,
    }
    (work_dir / "initial_weights.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[uq_compare] committee-scratch: random init from seed {seed} "
          f"({record['initial_weights_sha256'][:12]}), elements {record['atomic_numbers']}, "
          f"{compared} learnable tensors, none equal to the foundation's; "
          f"avg_num_neighbors {record['avg_num_neighbors']:.3f}, scale {scale}, shift {shift}")
    return record


def _foundation_argument(args):
    return next((item for item in args if hasattr(item, "readouts") and hasattr(item, "heads")), None)


def _cast_to_default_dtype(model):
    """Cast every floating tensor of ``model`` to the run's default dtype.

    MACE converts a foundation model to ``--default_dtype`` only when it
    downloads a named one; a file path (as here) is loaded as saved, float64
    for MACE-OMAT. ``configure_model`` then copies those float64 weights into a
    model built in the default dtype, and a float32 run fails at its first
    forward pass ("both inputs should have same dtype"; smoke run 2026-12-02).
    ``Module.to`` keeps the parameter objects, so ``requires_grad`` survives.
    """
    dtype = torch.get_default_dtype()
    found = {t.dtype for t in [*model.parameters(), *model.buffers()] if t.is_floating_point()}
    if found and found != {dtype}:
        model.to(dtype)
        print(f"[uq_compare] model cast to {dtype} (had {', '.join(sorted(map(str, found)))})")
    return model


def _checked_configure_model(*args, **kwargs):
    model, output_args = _original_configure_model(*args, **kwargs)
    run_args = args[0] if args else kwargs.get("args")
    if getattr(run_args, "_uq_scratch", False):
        if _foundation_argument(args) is not None or run_args.foundation_model is not None:
            raise RuntimeError("committee-scratch: a foundation model reached configure_model")
        reference = torch.load(run_args._uq_scratch_reference, map_location="cpu", weights_only=False)
        _check_scratch_model(model, reference, run_args._uq_scratch_architecture,
                             Path(run_args.work_dir), run_args.seed)
        del reference
    if getattr(run_args, "_uq_reinit_readout", False):
        _check_reinitialised_readout(model, _foundation_argument(args), Path(run_args.work_dir), run_args.seed)
        if getattr(run_args, "_uq_readout_from", None):
            _load_force_first_readout(model, Path(run_args._uq_readout_from), Path(run_args.work_dir))
    if getattr(run_args, "_uq_frozen_body", False):
        if run_args.freeze != FROZEN_BODY_LAYERS:
            raise RuntimeError(
                f"Frozen-body run expected freeze={FROZEN_BODY_LAYERS}, "
                f"got {run_args.freeze!r}"
            )
        if run_args.foundation_filter_elements:
            raise RuntimeError(
                "Frozen-body run must set foundation_filter_elements=False so "
                "the new heads start from random weights"
            )
        if getattr(run_args, "multiheads_finetuning", False):
            raise RuntimeError(
                "Frozen-body run must not enable multiheads_finetuning (replay)"
            )
        for name, parameter in model.named_parameters():
            if name.split(".")[0] in _DESCRIPTOR_PREFIXES:
                parameter.requires_grad = False
        foundation = _foundation_argument(args)
        if foundation is None:
            raise RuntimeError("Frozen-body run did not receive a foundation model")
        # load_foundations_elements copies the Bessel weights and the message
        # passing blocks but not the Agnesi distance transform.  Without this
        # the frozen "body" is not the foundation body.
        if foundation is not None:
            source_dt = getattr(
                foundation.radial_embedding, "distance_transform", None
            )
            target_dt = getattr(model.radial_embedding, "distance_transform", None)
            if (source_dt is None) != (target_dt is None):
                raise RuntimeError(
                    "Frozen-body copy: the distance transform exists on only one "
                    "of the foundation and the new model"
                )
            if source_dt is not None:
                if type(source_dt) is not type(target_dt):
                    raise RuntimeError(
                        "Frozen-body copy: distance-transform types differ "
                        f"({type(source_dt).__name__} vs {type(target_dt).__name__})"
                    )
                missing, unexpected = target_dt.load_state_dict(
                    source_dt.state_dict(), strict=False
                )
                if missing or unexpected:
                    raise RuntimeError(
                        "Frozen-body copy: distance transform not fully copied "
                        f"(missing={missing}, unexpected={unexpected})"
                    )
                target_state = target_dt.state_dict()
                for key, value in source_dt.state_dict().items():
                    target_value = target_state.get(key)
                    if target_value is None:
                        raise RuntimeError(
                            f"Frozen-body copy: missing distance-transform key {key!r}"
                        )
                    converted = value.to(
                        device=target_value.device, dtype=target_value.dtype
                    )
                    if target_value.shape != converted.shape or not torch.equal(
                        target_value, converted
                    ):
                        raise RuntimeError(
                            "Frozen-body copy: distance-transform tensor "
                            f"{key!r} does not match the foundation"
                        )
                print("[uq_compare] distance transform copied from the foundation")
        _check_foundation_and_initial_heads(model, foundation)
        if getattr(run_args, "_uq_warm_start_readout", False):
            if foundation is None:
                raise RuntimeError(
                    "warm start requested but no foundation model reached "
                    "configure_model"
                )
            if len(model.heads) != 1:
                raise RuntimeError(
                    "--warm-start-readout is only valid for the single-head "
                    f"probe, got {len(model.heads)} heads: {model.heads}"
                )
            # ScaleShiftMACE keeps a two-stage readout per head (an atomic
            # energy linear followed by the interaction readout), so copying
            # readouts[0] alone leaves the force-producing stage random.
            if len(foundation.readouts) != len(model.readouts):
                raise RuntimeError(
                    "warm start: foundation and probe have different readout "
                    f"stacks ({len(foundation.readouts)} vs "
                    f"{len(model.readouts)})"
                )
            for index, (source, target) in enumerate(
                zip(foundation.readouts, model.readouts)
            ):
                missing, unexpected = target.load_state_dict(
                    source.state_dict(), strict=False
                )
                if missing or unexpected:
                    raise RuntimeError(
                        f"warm-start readout stage {index} does not match the "
                        f"foundation: missing={missing}, "
                        f"unexpected={unexpected}"
                    )
            if hasattr(model, "scale_shift") and hasattr(foundation, "scale_shift"):
                # The foundation has one scalar scale/shift; a fresh multi-head
                # model allocates one entry per head.  Broadcast the scalar.
                target_state = model.scale_shift.state_dict()
                for key, value in foundation.scale_shift.state_dict().items():
                    if key not in target_state:
                        raise RuntimeError(
                            f"warm start: unexpected scale_shift key {key!r}"
                        )
                    target = target_state[key]
                    value = value.to(device=target.device, dtype=target.dtype)
                    if target.shape == value.shape:
                        target.copy_(value)
                    elif value.numel() == 1:
                        target.copy_(value.expand_as(target))
                    else:
                        raise RuntimeError(
                            "warm start: scale_shift shape mismatch for "
                            f"{key!r}: {tuple(value.shape)} vs "
                            f"{tuple(target.shape)}"
                        )
            print(
                "[uq_compare] warm-started the single probe readout from the "
                "foundation model"
            )
        print(
            f"[uq_compare] frozen body: {len(model.heads)} head(s) "
            f"{model.heads}, descriptors frozen, readouts trainable"
        )
    return _cast_to_default_dtype(model), output_args


def _checked_get_params_options(run_args, model):
    options = _original_get_params_options(run_args, model)
    if getattr(run_args, "_uq_frozen_body", False):
        trainable = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        leaked = [
            name for name in trainable if name.split(".")[0] in _DESCRIPTOR_PREFIXES
        ]
        if leaked:
            raise RuntimeError(
                f"Frozen-body run has trainable descriptor tensors: {leaked[:5]}"
            )
        if not trainable:
            raise RuntimeError("Frozen-body run has no trainable parameters")
        unexpected = [
            name for name in trainable
            if not name.startswith(("readouts", "scale_shift"))
        ]
        if unexpected:
            raise RuntimeError(
                "Frozen-body run has trainable tensors outside the readouts: "
                f"{unexpected[:5]}"
            )
        n_trainable = sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        )
        n_total = sum(parameter.numel() for parameter in model.parameters())
        print(
            f"[uq_compare] frozen-body check passed: {n_trainable:,} trainable "
            f"of {n_total:,} parameters ({100 * n_trainable / n_total:.2f}%)"
        )
    return options


mace_run_train.configure_model = _checked_configure_model
mace_run_train.get_params_options = _checked_get_params_options


DEFAULT_SEEDS = (123, 124, 125)
MAX_SEEDS = 8
MIN_COMMITTEE_SEEDS = 3  # committee arms: one member per seed, at least three
MULTIHEAD_SEEDS = 3  # multihead-bootstrap: one replay head per seed, the first three
TARGET_HEADS = ("uq_head_123", "uq_head_124", "uq_head_125")
MHC_HEAD_TEMPLATE = "mhc_head_{index}"
SHALLOW_HEAD_TEMPLATE = "shallow_head_{index}"
FROZEN_BODY_LAYERS = 6
# Frozen-body readouts start from random weights and must absorb a large
# cohesive-energy offset, so the 1:1 energy:force objective is energy-dominated
# and force error grows during training (lif_uq_mhc_001).  The defaults below
# apply only to the frozen arms; the Exp 2 arms keep 1:1.
FROZEN_FORCES_WEIGHT = 100.0
FROZEN_ENERGY_WEIGHT = 0.0
FROZEN_LEARNING_RATE = 1e-3
FROZEN_PATIENCE = 50
SMOKE_LEARNING_DROP = 0.10
SMOKE_MAX_REGRESSION_FROM_BEST = 0.05
SMOKE_ALREADY_GOOD_RMSE = 0.05

# Run defaults: the runner needs no flags. The block-split inputs live under
# ``dataset/xyz_files/uq_splits`` and are auto-downloaded from the HF dataset
# repo when missing. The no-flag default is the current experiment: the
# frozen-body MHC plus its point-estimate control. Previous-result merging is
# automatic when the Exp 2 run directory is present.
DEFAULT_SPLIT_DIR = DATA_DIR / XYZ_DIR / "uq_splits"
DEFAULT_RUN_ID = "lif_uq_mhc_003"
PREVIOUS_RUN_ID = "lif_uq_001"

UQ_DATASET_REPO = f"{PREFIX_HF}/li_f_uq_splits_v2"
UQ_SPLIT_FILENAMES = ("uq_train.extxyz", "uq_valid.extxyz", "uq_test.extxyz")


def _ensure_split_files(paths: list[Path]) -> None:
    """Download any missing split file from the UQ dataset repo on the Hub.

    Private repo: requires ``HF_TOKEN`` (or ``huggingface-cli login``). Skips the
    network entirely when every file is already present locally.
    """
    missing = [path for path in paths if not path.is_file()]
    if not missing:
        return
    print(f"Downloading UQ splits from {UQ_DATASET_REPO} ...")
    allow_patterns = [*UQ_SPLIT_FILENAMES, "uq_manifest.json"]
    for parent in {path.parent for path in missing}:
        parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=UQ_DATASET_REPO,
            repo_type="dataset",
            local_dir=str(parent),
            allow_patterns=allow_patterns,
        )
    still_missing = [path for path in paths if not path.is_file()]
    if still_missing:
        raise FileNotFoundError(
            f"Could not obtain split file(s) from {UQ_DATASET_REPO}: {still_missing}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Compare foundation-model UQ ensembles on held-out DFT data.")
    )
    parser.add_argument(
        "--train-file", type=Path, default=DEFAULT_SPLIT_DIR / "uq_train.extxyz"
    )
    parser.add_argument(
        "--valid-file", type=Path, default=DEFAULT_SPLIT_DIR / "uq_valid.extxyz"
    )
    parser.add_argument(
        "--calibration-file", type=Path, default=None,
        help="Separate calibration split; omit only to reuse validation as in legacy runs.",
    )
    parser.add_argument(
        "--test-file", type=Path, default=DEFAULT_SPLIT_DIR / "uq_test.extxyz"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR / "uq_diffusion_comparison",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help=f"Run directory name (default: {DEFAULT_RUN_ID}; 'lif_uq_mhc_smoke' with --smoke-test)",
    )
    parser.add_argument("--model-key", default="mace_omat_medium")
    parser.add_argument(
        "--foundation-file", type=Path, default=None,
        help="Start from this model file instead of the registry's for --model-key (same architecture)",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument(
        "--forces-weight",
        type=float,
        default=None,
        help=(
            "Weight of the force term in the UniversalLoss. Default: 100 for "
            "the frozen-body arms (MHC and probe), 1.0 otherwise."
        ),
    )
    parser.add_argument(
        "--energy-weight",
        type=float,
        default=None,
        help=(
            "Weight of the energy term. Default: 0 for the frozen-body arms "
            "(force-focused; the E0 offset otherwise dominates) and 1.0 "
            "otherwise."
        ),
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help=(
            "Early-stopping patience on the validation loss. Default: 50 for "
            "the frozen-body arms, max_epochs + 1 (disabled) otherwise."
        ),
    )
    parser.add_argument(
        "--warm-start-readout",
        action="store_true",
        help=(
            "ABLATION, not the paper's recipe: initialise the single frozen "
            "probe head from the foundation readout. Requires --energy-weight 0 "
            "because the foundation E0 reference differs from the QE one."
        ),
    )
    parser.add_argument(
        "--smoke-epochs",
        type=int,
        default=20,
        help=(
            "Epochs per frozen arm in --smoke-test (default: 20). The learning "
            "gate aborts if validation force RMSE does not fall by 10%% or "
            "drifts 5%% above its best value."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--valid-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help=(
            "Learning rate. Default: 1e-3 for the frozen-body arms (readouts "
            "only), 5e-4 otherwise."
        ),
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help=(
            "L2 penalty of MACE's optimiser on the interaction and product weights "
            "(default: 0; MACE's own 5e-7 outweighs the loss of a model with meV/A "
            "errors, ADR-0009, result of 2027-01-01). A run stops if the penalty "
            "exceeds 1%% of its training loss"
        ),
    )
    parser.add_argument(
        "--train-rmse-limit",
        type=float,
        default=None,
        metavar="MEV_PER_A",
        help=(
            "Largest force RMSE on the training frames that a full fine-tune may end "
            "with (training check, ADR-0009): 5%% above that of the frozen body with a solved "
            "last layer. A committee whose first member fails is stopped (default: no limit)"
        ),
    )
    parser.add_argument(
        "--seeds",
        default=",".join(map(str, DEFAULT_SEEDS)),
        help=(
            f"1-{MAX_SEEDS} unique seeds. The committee arms train one member "
            f"per seed (at least {MIN_COMMITTEE_SEEDS}); multihead-bootstrap uses "
            f"the first {MULTIHEAD_SEEDS}; the MHC, probe, snapshots and the "
            "other single-run arms use the first."
        ),
    )
    parser.add_argument(
        "--scratch-lr",
        type=float,
        default=0.01,
        help="Learning rate of the committee-scratch members (default: 0.01, MACE's from-scratch default)",
    )
    parser.add_argument(
        "--scratch-epochs",
        type=int,
        default=300,
        help="Epoch budget of each committee-scratch member (default: 300)",
    )
    parser.add_argument(
        "--first-member-only",
        action="store_true",
        help=(
            "ADR-0009 rule 3 control: train only the first member of each committee "
            "arm given (committee arms only), with the bootstrap draw, name and recipe "
            "it has in the full committee. Pass exactly one --seeds value, the first "
            "seed of the committee's seed set (more are refused), and the doubled "
            "--epochs or --scratch-epochs"
        ),
    )
    parser.add_argument(
        "--reference-energy-shift",
        type=float,
        default=0.0,
        metavar="EV_PER_ATOM",
        help=(
            "Added to the isolated-atom reference energy of every element "
            "(ENERGY_OFFSET comes from 20 Ry inputs; ADR-0008, result note 2026-12-17; default: 0)"
        ),
    )
    parser.add_argument("--snapshot-count", type=int, default=3)
    parser.add_argument(
        "--snapshot-burn-in-cycles",
        type=int,
        default=0,
        help=(
            "Warm-restart cycles trained before the kept ones and discarded, so "
            "every snapshot member comes from a converged cycle (default: 0)"
        ),
    )
    parser.add_argument(
        "--snapshot-cycle-epochs",
        type=int,
        default=None,
        help=(
            "Epochs per warm-restart cycle (default: --epochs // --snapshot-count). "
            "Set per label rung to hold the optimiser steps per cycle fixed."
        ),
    )
    parser.add_argument("--bootstrap-block-size", type=int, default=5)
    parser.add_argument(
        "--no-bootstrap-committee",
        action="store_false",
        dest="bootstrap_committee",
        help="Disable per-member training-data bootstrap (default: enabled)",
    )
    parser.add_argument("--pt-train-file", default="omat")
    parser.add_argument("--pt-samples", type=int, default=1000)
    parser.add_argument(
        "--arms",
        default=None,
        help=(
            "Comma-separated arms to train/evaluate: committee, committee-reinit, "
            "committee-forcefirst, committee-scratch, snapshots, "
            "multihead-bootstrap, mhc, frozen-probe, shallow-nll, llpr, "
            "zero-shot. Defaults to "
            "mhc,frozen-probe (Experiment 3). Pass committee,snapshots,"
            "multihead-bootstrap to reproduce Experiment 2."
        ),
    )
    parser.add_argument(
        "--mhc-heads",
        type=int,
        default=8,
        help="Number of frozen-body committee heads (default: 8, as in the paper)",
    )
    parser.add_argument(
        "--mhc-split",
        choices=("overlapping", "disjoint"),
        default="overlapping",
        help=(
            "How to split training data across MHC heads. Overlapping samples "
            "a fraction of the frames per head (default); disjoint gives each "
            "head a unique slice, which is data-starved at 214 frames."
        ),
    )
    parser.add_argument(
        "--mhc-overlap",
        type=float,
        default=0.8,
        help="Fraction of frames per head for --mhc-split overlapping (default: 0.8)",
    )
    parser.add_argument(
        "--mhc-epochs",
        type=int,
        default=120,
        help=(
            "Epoch budget for the frozen-body MHC. An epoch is one pass over "
            "the concatenated head sets; with the default 8 heads x 80%% this "
            "is about 10k gradient updates."
        ),
    )
    parser.add_argument(
        "--probe-epochs",
        type=int,
        default=600,
        help="Epoch budget for the frozen-body single-head point estimate",
    )
    parser.add_argument(
        "--shallow-heads",
        type=int,
        default=4,
        help="Heads of the NLL-trained shallow ensemble (shallow-nll arm)",
    )
    parser.add_argument(
        "--shallow-epochs",
        type=int,
        default=120,
        help=(
            "Epochs of the shallow-nll arm (default: 120, as --mhc-epochs). An "
            "epoch is one pass over the full training set; every step runs all "
            "heads, so it costs about --shallow-heads frozen-head updates"
        ),
    )
    parser.add_argument(
        "--shallow-warmup-fraction",
        type=float,
        default=0.2,
        help="Fraction of shallow-nll epochs trained with per-head force MSE before the NLL",
    )
    parser.add_argument(
        "--shallow-nll-restart",
        action="store_true",
        help=(
            "Run the shallow-nll warm-up as a full cosine cycle (as the MHC heads' "
            "training) and start the NLL phase with a fresh optimiser and cosine"
        ),
    )
    parser.add_argument(
        "--shallow-nll-lr",
        type=float,
        default=None,
        help=(
            "Peak learning rate of the NLL phase with --shallow-nll-restart or "
            "--shallow-warmup-trainer mace (default: the warm-up's)"
        ),
    )
    parser.add_argument(
        "--shallow-warmup-trainer",
        choices=("own", "mace"),
        default="own",
        help=(
            "Who trains the shallow-nll warm-up. 'own': this module's loop, per-head "
            "force MSE. 'mace': MACE's own trainer, the MHC recipe (loss, optimiser, "
            "batch, cosine over the warm-up) with every head on every frame; the NLL "
            "phase then starts from that model with a fresh optimiser"
        ),
    )
    parser.add_argument(
        "--shallow-heads-per-pass",
        type=int,
        default=0,
        help=(
            "Shallow-nll heads evaluated in one model pass (0: all, the default; "
            "1: one pass per head). Same forces either way; halved on a CUDA OOM"
        ),
    )
    parser.add_argument(
        "--shallow-patience",
        type=int,
        default=FROZEN_PATIENCE,
        help="NLL-phase epochs without validation-NLL improvement before stopping",
    )
    parser.add_argument(
        "--llpr-max-train-frames",
        type=int,
        default=300,
        help="Training frames used to build the LLPR covariance (random subset if more)",
    )
    parser.add_argument(
        "--llpr-energy-weight",
        type=float,
        default=0.0,
        help="Weight of the energy term f f^T in the LLPR covariance (default off)",
    )
    parser.add_argument(
        "--llpr-model",
        type=Path,
        default=None,
        help="Trained frozen-probe model for the llpr arm when frozen-probe is not run",
    )
    parser.add_argument(
        "--llpr-head",
        default=None,
        help="Head of --llpr-model (default: its only head)",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help=(
            "Seed for the MHC head split and the LLPR training-frame subset. "
            "Default: the first of --seeds, so each seed set redraws them "
            "(ADR-0007, revised 2026-12-02)"
        ),
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short MHC + probe check before any full run",
    )
    parser.add_argument(
        "--smoke-frames",
        type=int,
        default=8,
        help="Test frames used by the smoke-test checks",
    )
    parser.add_argument(
        "--include-summary",
        type=Path,
        action="append",
        default=[],
        help="Merge methods from a previous uq_summary.json (repeatable)",
    )
    parser.add_argument(
        "--reference-mhc-model", type=Path, default=None,
        help="Evaluate a saved four-head pilot MHC on this run's calibration and test frames.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove an existing output run directory before starting",
    )
    parser.add_argument("--skip-multihead", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument(
        "--validation",
        choices=("epoch", "end"),
        default="epoch",
        help=(
            "'epoch' (legacy): validate every epoch, keep the best-validation "
            "checkpoint and stop early on patience. 'end': fixed epoch budget, "
            "the last epoch is the model (ADR-0004); MACE validates only on the "
            "epochs whose checkpoint is kept, and shallow-nll only once at the end."
        ),
    )
    parser.add_argument(
        "--llpr-jacobian-chunk",
        type=int,
        default=1,
        help=(
            "Feature rows per LLPR backward pass (>1 batches them with vmap; "
            "falls back to 1 if the batched rows fail a check on the first frame)"
        ),
    )
    return parser.parse_args()


ALL_ARMS = (
    "committee",
    "committee-reinit",
    "committee-forcefirst",
    "committee-scratch",
    "snapshots",
    "multihead-bootstrap",
    "mhc",
    "frozen-probe",
    "shallow-nll",
    "llpr",
    "zero-shot",
)
DEFAULT_ARMS = ("mhc", "frozen-probe")


def parse_arms(value: str | None, smoke_test: bool = False) -> tuple[str, ...]:
    if value is None:
        return ("mhc", "frozen-probe") if smoke_test else DEFAULT_ARMS
    if value.strip().lower() == "all":
        return ALL_ARMS
    arms = tuple(part.strip() for part in value.split(",") if part.strip())
    unknown = sorted(set(arms) - set(ALL_ARMS))
    if unknown:
        raise ValueError(
            f"Unknown arm(s): {', '.join(unknown)}. Choose from {', '.join(ALL_ARMS)}"
        )
    if not arms:
        raise ValueError("--arms must list at least one arm")
    return arms


def resolve_seeds(options: argparse.Namespace) -> None:
    """Parse ``--seeds`` and default ``--split-seed`` to the first seed of the set."""
    options.seeds = parse_seeds(options.seeds)
    if options.split_seed is None:
        options.split_seed = options.seeds[0]


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Seeds must be comma-separated integers"
        ) from exc
    if not 1 <= len(seeds) <= MAX_SEEDS or len(set(seeds)) != len(seeds):
        raise ValueError(f"Provide 1 to {MAX_SEEDS} unique seeds, got {value!r}")
    return seeds


def check_seed_count(arms: Iterable[str], seeds: list[int], skip_multihead: bool = False,
                     first_member_only: bool = False) -> None:
    """Refuse a seed set too small for the requested arms (SystemExit).

    Each committee arm trains one member per seed and needs at least
    ``MIN_COMMITTEE_SEEDS``; multihead-bootstrap uses the first
    ``MULTIHEAD_SEEDS`` seeds and needs that many. With ``first_member_only``
    (the rule-3 control) every arm must be a committee arm and exactly one
    seed is given: the first of the committee's seed set. Extra seeds are
    refused rather than ignored, so the manifests name the one member trained.
    """
    arms = set(arms)
    if first_member_only:
        others = sorted(arms - set(COMMITTEE_ARMS))
        if others or not arms:
            raise SystemExit(
                "--first-member-only trains the first member of a committee arm "
                f"(ADR-0009 rule 3); not committee arms: {', '.join(others) or 'none given'}"
            )
        if len(seeds) != 1:
            raise SystemExit(
                "--first-member-only takes exactly one --seeds value, the first seed of "
                f"the committee's seed set; got {len(seeds)} ({','.join(map(str, seeds))})"
            )
        return
    if arms & set(COMMITTEE_ARMS) and len(seeds) < MIN_COMMITTEE_SEEDS:
        raise SystemExit(
            f"The committee arms need at least {MIN_COMMITTEE_SEEDS} --seeds "
            f"(one member per seed), got {len(seeds)}"
        )
    if "multihead-bootstrap" in arms and not skip_multihead and len(seeds) < MULTIHEAD_SEEDS:
        raise SystemExit(
            f"The multihead-bootstrap arm needs at least {MULTIHEAD_SEEDS} --seeds "
            f"(it uses the first {MULTIHEAD_SEEDS}), got {len(seeds)}"
        )


def _read_frames(path: Path, require_labels: bool = True) -> list[Atoms]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    frames = read(path, index=":")
    if isinstance(frames, Atoms):
        frames = [frames]
    if not frames:
        raise ValueError(f"Dataset file contains no frames: {path}")
    if require_labels:
        for index, atoms in enumerate(frames):
            if ENERGY_KEY not in atoms.info or FORCE_KEY not in atoms.arrays:
                raise ValueError(
                    f"Frame {index} in {path} lacks {ENERGY_KEY} or {FORCE_KEY}"
                )
            forces = np.asarray(atoms.arrays[FORCE_KEY])
            if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
                raise ValueError(f"Invalid force labels in frame {index} of {path}")
            if not np.isfinite(float(atoms.info[ENERGY_KEY])):
                raise ValueError(f"Invalid energy label in frame {index} of {path}")
    return list(frames)


def _isolated_atom_energies(frames: list[Atoms], shift: float = 0.0) -> dict[int, float]:
    """Restrict the isolated-atom reference to species actually in the data.

    ``shift`` (eV per atom) is added to the reference of every species.

    ``ENERGY_OFFSET`` carries B as well as Li and F.  The UQ splits are Li/F
    only, and MACE builds one atomic-energy entry per species in the data, so
    passing the unfiltered dictionary fails with a 2-vs-3 shape mismatch.
    """
    present = {int(number) for atoms in frames for number in atoms.numbers}
    missing = sorted(present - set(ENERGY_OFFSET))
    if missing:
        raise ValueError(
            f"No isolated-atom reference energy for Z={missing}; add it to ENERGY_OFFSET"
        )
    return {number: ENERGY_OFFSET[number] + shift for number in sorted(present)}


def _make_bootstrap_files(
    train_frames: list[Atoms],
    output_dir: Path,
    seeds: list[int],
    block_size: int,
    names: list[str] | None = None,
) -> dict[str, Path]:
    by_group: dict[str, list[Atoms]] = defaultdict(list)
    for atoms in train_frames:
        group = str(atoms.info.get("config_type", "all"))
        by_group[group].append(atoms)

    if names is None:
        # The default names are the multihead-bootstrap replay heads: one per
        # seed, at most three. Slicing them would silently drop seeds.
        if len(seeds) > len(TARGET_HEADS):
            raise ValueError(
                f"{len(seeds)} seeds but only {len(TARGET_HEADS)} default head names; "
                "pass one name per seed"
            )
        names = list(TARGET_HEADS[: len(seeds)])
    if len(names) != len(seeds) or len(set(names)) != len(names):
        raise ValueError("Bootstrap file names must be unique, one per seed")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for head_index, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        sampled: list[Atoms] = []
        for group_frames in by_group.values():
            size = len(group_frames)
            width = min(max(1, block_size), size)
            group_sample: list[Atoms] = []
            while len(group_sample) < size:
                start = int(rng.integers(0, size - width + 1))
                group_sample.extend(group_frames[start : start + width])
            sampled.extend(group_sample[:size])

        name = names[head_index]
        path = output_dir / f"{name}_bootstrap.extxyz"
        write(path, sampled, format="extxyz")
        paths[name] = path
    return paths


def _make_disjoint_head_files(
    train_frames: list[Atoms],
    output_dir: Path,
    n_heads: int,
    seed: int,
    names: list[str] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Split the training set into disjoint, group-stratified head files.

    Every frame is assigned to exactly one head, and the assignment is
    stratified by ``config_type`` so each environment appears in every head.
    At the project's scale (214 frames) eight heads give ~27 frames per head;
    use the default overlapping split instead. This remains available for the
    reduced-scale comparison.
    """
    if n_heads < 2:
        raise ValueError("The multi-head committee needs at least two heads")
    if len(train_frames) < n_heads:
        raise ValueError(
            f"Cannot split {len(train_frames)} training frames into {n_heads} heads"
        )

    names = names or [MHC_HEAD_TEMPLATE.format(index=index) for index in range(n_heads)]
    if len(names) != n_heads or len(set(names)) != n_heads:
        raise ValueError("Head names must be unique and match --mhc-heads")

    by_group: dict[str, list[int]] = defaultdict(list)
    for index, atoms in enumerate(train_frames):
        by_group[str(atoms.info.get("config_type", "all"))].append(index)

    rng = np.random.default_rng(seed)
    assignments: list[list[int]] = [[] for _ in range(n_heads)]
    offset = 0
    for group in sorted(by_group):
        indices = np.asarray(by_group[group], dtype=int)
        order = rng.permutation(len(indices))
        for position, local_index in enumerate(order):
            assignments[(offset + position) % n_heads].append(
                int(indices[local_index])
            )
        offset += len(indices)

    if any(not assigned for assigned in assignments):
        raise ValueError(
            "Disjoint split produced an empty head; lower --mhc-heads or add data"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    split_record: dict[str, Any] = {
        "seed": seed,
        "n_heads": n_heads,
        "n_frames_total": len(train_frames),
        "heads": {},
    }
    for name, assigned in zip(names, assignments):
        selected = sorted(assigned)
        path = output_dir / f"{name}_train.extxyz"
        write(path, [train_frames[index] for index in selected], format="extxyz")
        paths[name] = path
        group_counts: dict[str, int] = defaultdict(int)
        for index in selected:
            group_counts[str(train_frames[index].info.get("config_type", "all"))] += 1
        split_record["heads"][name] = {
            "n_frames": len(selected),
            "frame_indices": selected,
            "by_group": dict(sorted(group_counts.items())),
        }

    split_path = output_dir / "mhc_split.json"
    split_path.write_text(json.dumps(split_record, indent=2), encoding="utf-8")
    counts = {name: len(assigned) for name, assigned in zip(names, assignments)}
    print(f"Disjoint MHC head split ({len(train_frames)} frames): {counts}")
    print(f"Split manifest: {split_path}")
    return paths, split_record


def _make_overlapping_head_files(
    train_frames: list[Atoms],
    output_dir: Path,
    n_heads: int,
    seed: int,
    fraction: float = 0.8,
    names: list[str] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Give each head an independent random subset of the full training set.

    This is the paper's "overlapping" split.  At 214 frames, disjoint heads see
    ~27-54 frames each; overlapping heads see ~80% (~170) and remain trainable.
    The train/valid/test split is untouched; only the head assignment changes.
    """
    if n_heads < 2:
        raise ValueError("The multi-head committee needs at least two heads")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("--mhc-overlap must be in (0, 1]")
    if len(train_frames) < n_heads:
        raise ValueError(
            f"Cannot split {len(train_frames)} training frames into {n_heads} heads"
        )

    names = names or [MHC_HEAD_TEMPLATE.format(index=index) for index in range(n_heads)]
    if len(names) != n_heads or len(set(names)) != n_heads:
        raise ValueError("Head names must be unique and match --mhc-heads")

    by_group: dict[str, list[int]] = defaultdict(list)
    for index, atoms in enumerate(train_frames):
        by_group[str(atoms.info.get("config_type", "all"))].append(index)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    split_record: dict[str, Any] = {
        "split": "overlapping",
        "fraction": fraction,
        "seed": seed,
        "n_heads": n_heads,
        "n_frames_total": len(train_frames),
        "heads": {},
    }
    for head_index, name in enumerate(names):
        rng = np.random.default_rng(seed + head_index)
        selected: list[int] = []
        for group in sorted(by_group):
            indices = np.asarray(by_group[group], dtype=int)
            take = max(1, int(round(len(indices) * fraction)))
            take = min(take, len(indices))
            chosen = rng.choice(len(indices), size=take, replace=False)
            selected.extend(int(indices[position]) for position in chosen)
        selected.sort()
        path = output_dir / f"{name}_train.extxyz"
        write(path, [train_frames[index] for index in selected], format="extxyz")
        paths[name] = path
        group_counts: dict[str, int] = defaultdict(int)
        for index in selected:
            group_counts[str(train_frames[index].info.get("config_type", "all"))] += 1
        split_record["heads"][name] = {
            "n_frames": len(selected),
            "frame_indices": selected,
            "by_group": dict(sorted(group_counts.items())),
        }

    split_path = output_dir / "mhc_split.json"
    split_path.write_text(json.dumps(split_record, indent=2), encoding="utf-8")
    counts = {name: split_record["heads"][name]["n_frames"] for name in names}
    print(
        f"Overlapping MHC head split ({len(train_frames)} frames, "
        f"fraction {fraction:g}): {counts}"
    )
    print(f"Split manifest: {split_path}")
    return paths, split_record


def _make_hyperparams(
    args: argparse.Namespace,
    train_file: Path,
    valid_file: Path,
    epochs: int | None = None,
    forces_weight: float | None = None,
    energy_weight: float | None = None,
    patience: int | None = None,
    lr: float | None = None,
    eval_interval: int = 1,
):
    max_epochs = epochs or args.epochs
    values: dict[str, Any] = {
        "r_max": 6.0,
        "max_num_epochs": max_epochs,
        "batch_size": args.batch_size,
        "valid_batch_size": args.valid_batch_size,
        "patience": patience if patience is not None else max_epochs + 1,
        "eval_interval": eval_interval,
        "valid_frac": 0.1,
        "loss": "universal",
        "forces_weight": forces_weight if forces_weight is not None else 1.0,
        "energy_weight": energy_weight if energy_weight is not None else 1.0,
        "swa": False,
        "num_channels": 128,
        "num_cutoff_basis": 5,
        "max_L": 1,
        "max_ell": 3,
        "num_interactions": 2,
        "correlation": 3,
        "num_radial_basis": 8,
        "lora": False,
        "ema": False,
        "weight_decay": getattr(args, "weight_decay", 0.0),
        "lr": lr
        if lr is not None
        else (args.learning_rate if args.learning_rate is not None else 5e-4),
        "train_file": str(train_file),
        "valid_file": str(valid_file),
    }
    return MaceTrainingHyperparams(**values)


def _configure_run(
    args: argparse.Namespace,
    config: Mace_TrainerConfig,
    run_name: str,
    run_dir: Path,
    train_file: Path,
    valid_file: Path,
    test_file: Path,
    seed: int,
    scheduler_t0: int,
    freeze: int | None = None,
    foundation_filter_elements: bool | None = None,
    checkpoint_epochs: set[int] | None = None,
    energy_offset: dict[int, float] | None = None,
    save_all_checkpoints: bool | None = None,
) -> None:
    global _ACTIVE_CHECKPOINT_EPOCHS
    _ACTIVE_CHECKPOINT_EPOCHS = checkpoint_epochs
    if energy_offset is None:
        energy_offset = dict(ENERGY_OFFSET)
    hp = config.hyperparams
    args.name = run_name
    args.seed = seed
    args.train_file = str(train_file)
    args.valid_file = str(valid_file)
    args.test_file = str(test_file)
    args.valid_fraction = hp.valid_frac
    args.E0s = repr(energy_offset)
    args.energy_key = ENERGY_KEY
    args.forces_key = FORCE_KEY
    args.foundation_model = str(config.model.path)
    args.default_dtype = config.dtype
    args.device = config.device
    args.model = "MACE"
    args.r_max = hp.r_max
    args.num_channels = hp.num_channels
    args.num_cutoff_basis = hp.num_cutoff_basis
    args.max_L = hp.max_L
    args.max_ell = hp.max_ell
    args.num_interactions = hp.num_interactions
    args.correlation = hp.correlation
    args.num_radial_basis = hp.num_radial_basis
    args.loss = hp.loss
    args.forces_weight = hp.forces_weight
    args.energy_weight = hp.energy_weight
    args.valid_batch_size = hp.valid_batch_size
    args.batch_size = hp.batch_size
    args.max_num_epochs = hp.max_num_epochs
    args.patience = hp.patience
    args.eval_interval = hp.eval_interval
    args.lr = hp.lr
    args.optimizer = hp.optimizer
    args.amsgrad = hp.amsgrad
    args.weight_decay = hp.weight_decay
    args.clip_grad = hp.clip_grad
    args.swa = hp.swa
    args.ema = hp.ema
    args.ema_decay = hp.ema_decay
    args.pin_memory = hp.pin_memory
    args.wandb = False
    args.multiheads_finetuning = False
    args.freeze = freeze
    if foundation_filter_elements is not None:
        args.foundation_filter_elements = foundation_filter_elements
    args._uq_frozen_body = bool(freeze)
    args.work_dir = str(run_dir)
    args.checkpoints_dir = str(run_dir / "checkpoints")
    args.results_dir = str(run_dir / "results")
    args.model_dir = str(run_dir / "models")
    args.log_dir = str(run_dir / "logs")
    save_snapshot_checkpoints = scheduler_t0 < hp.max_num_epochs
    args.keep_checkpoints = save_snapshot_checkpoints
    # MACE writes a checkpoint only on validation epochs, and otherwise only
    # when the validation loss improves; ``save_all_checkpoints`` makes it
    # write the scheduled epochs (``checkpoint_epochs``) whatever the loss.
    args.save_all_checkpoints = (
        save_snapshot_checkpoints if save_all_checkpoints is None else save_all_checkpoints
    )
    args.scheduler = "CosineAnnealingWarmRestarts"
    args.cosine_T_0 = scheduler_t0
    args.cosine_T_mult = 1
    args.cosine_eta_min = 1e-6


def _run_training(
    options: argparse.Namespace,
    run_name: str,
    run_dir: Path,
    train_file: Path,
    valid_file: Path,
    test_file: Path,
    seed: int,
    scheduler_t0: int,
    multihead_files: dict[str, Path] | None = None,
    head_files: dict[str, Path] | None = None,
    freeze: int | None = None,
    foundation_filter_elements: bool | None = None,
    epochs: int | None = None,
    energy_offset: dict[int, float] | None = None,
    warm_start_readout: bool = False,
    reinit_readout: bool = False,
    readout_from: Path | None = None,
    scratch_architecture: dict[str, Any] | None = None,
    scratch_reference: Path | None = None,
) -> Path:
    if multihead_files is not None and head_files is not None:
        raise ValueError("Pass either multihead_files (replay) or head_files (MHC)")
    scratch = scratch_architecture is not None
    if scratch and (freeze is not None or warm_start_readout or reinit_readout or readout_from
                    or multihead_files or head_files or scratch_reference is None):
        raise ValueError("A from-scratch run is a single-head full training checked against scratch_reference")
    if readout_from is not None and not reinit_readout:
        raise ValueError("readout_from replaces a re-initialised readout; pass reinit_readout=True")
    if reinit_readout:
        # Full fine-tune whose readout MACE leaves at its seeded random init.
        if freeze is not None or warm_start_readout or multihead_files or head_files:
            raise ValueError("reinit_readout is for a single-head full fine-tune")
        foundation_filter_elements = False

    if energy_offset is None:
        energy_offset = _isolated_atom_energies(
            _read_frames(train_file)
            + _read_frames(valid_file)
            + _read_frames(test_file),
            getattr(options, "reference_energy_shift", 0.0),
        )
    print(f"[uq_compare] {run_name}: atomic reference energies (eV) {energy_offset}")

    run_dir.mkdir(parents=True, exist_ok=False)
    # MACE creates this folder only when it writes a checkpoint, but saves the
    # final model into it; the shallow ensemble's 0-epoch init run writes none.
    (run_dir / "checkpoints").mkdir()
    frozen = freeze is not None
    force_weight = getattr(options, "forces_weight", None)
    if force_weight is None:
        force_weight = FROZEN_FORCES_WEIGHT if frozen else 1.0
    energy_weight = getattr(options, "energy_weight", None)
    if energy_weight is None:
        energy_weight = FROZEN_ENERGY_WEIGHT if frozen else 1.0
    learning_rate = getattr(options, "learning_rate", None)
    if learning_rate is None:
        learning_rate = FROZEN_LEARNING_RATE if frozen else 5e-4
    if scratch:
        learning_rate = options.scratch_lr
    budget = epochs or options.epochs
    # "end": a fixed epoch budget and the last epoch's model (ADR-0004).  MACE
    # still needs a validation pass to write a checkpoint, so it validates
    # only on the epochs whose checkpoint is kept: the last one, or every
    # epoch of a warm-restart run (its cycle ends are not evenly divisible).
    end_only = getattr(options, "validation", "epoch") == "end"
    snapshot_run = scheduler_t0 < budget
    patience = getattr(options, "patience", None)
    if end_only:
        patience = budget + 1
    elif patience is None:
        patience = FROZEN_PATIENCE if frozen else None
    eval_interval = 1 if (snapshot_run or not end_only) else max(1, budget - 1)
    if warm_start_readout and energy_weight != 0.0:
        raise RuntimeError(
            "warm-start readout is force-only; pass --energy-weight 0"
        )
    if not end_only and frozen and patience is not None and patience >= budget:
        print(
            f"[uq_compare] warning: patience={patience} is not below the epoch "
            f"budget {budget}; early stopping will not trigger"
        )
    print(
        f"[uq_compare] {run_name}: forces_weight={force_weight:g}, "
        f"energy_weight={energy_weight:g}, lr={learning_rate:g}, "
        f"weight_decay={getattr(options, 'weight_decay', 0.0):g}, "
        f"patience={patience}, epochs={budget}, dtype={options.dtype}, "
        f"validation={'end' if end_only else 'every epoch'} (eval_interval={eval_interval})"
        + (", from scratch (no foundation weights)" if scratch else "")
    )
    hyperparams = _make_hyperparams(
        options,
        train_file,
        valid_file,
        epochs=epochs,
        forces_weight=force_weight,
        energy_weight=energy_weight,
        patience=patience,
        lr=learning_rate,
        eval_interval=eval_interval,
    )
    if scratch:  # the written mace_config.json then shows the architecture trained
        for key in ("r_max", "num_channels", "max_L", "max_ell", "num_interactions", "correlation",
                    "num_radial_basis", "num_cutoff_basis"):
            setattr(hyperparams, key, scratch_architecture[key])
    config = Mace_TrainerConfig(
        model_key=options.model_key,
        device=options.device,
        dtype=options.dtype,
        hyperparams=hyperparams,
        metadata=MaceTrainingMetadata(experiment_name=run_name, seed=seed),
    )
    config.metadata.config_path = str(run_dir / "mace_config.json")

    total_epochs = hyperparams.max_num_epochs
    checkpoint_epochs: set[int] | None = None
    if scheduler_t0 < total_epochs:
        # Warm-restart arm: keep only the cycle-end states that the snapshot
        # exporter will load.  Everything else is skipped at write time.
        cycles = total_epochs // scheduler_t0
        checkpoint_epochs = {
            min(index * scheduler_t0 - 1, total_epochs - 1)
            for index in range(1, cycles + 1)
        }
    elif end_only:
        checkpoint_epochs = {total_epochs - 1}

    parser = build_default_arg_parser()
    mace_args = parser.parse_args(["--name", run_name])
    _configure_run(
        mace_args,
        config,
        run_name,
        run_dir,
        train_file,
        valid_file,
        test_file,
        seed,
        scheduler_t0,
        freeze=freeze,
        foundation_filter_elements=foundation_filter_elements,
        checkpoint_epochs=checkpoint_epochs,
        energy_offset=energy_offset,
        save_all_checkpoints=True if end_only else None,
    )
    mace_args.num_workers = options.num_workers
    mace_args._uq_warm_start_readout = bool(warm_start_readout)
    mace_args._uq_reinit_readout = bool(reinit_readout)
    mace_args._uq_readout_from = str(readout_from) if readout_from is not None else None
    mace_args._uq_scratch = scratch
    if scratch:
        _apply_scratch_architecture(mace_args, scratch_architecture)
        mace_args._uq_scratch_reference = str(scratch_reference)
        mace_args._uq_scratch_architecture = scratch_architecture

    if multihead_files is not None:
        mace_args.multiheads_finetuning = True
        mace_args.pt_train_file = options.pt_train_file
        mace_args.pt_valid_file = None
        mace_args.num_samples_pt = options.pt_samples
        mace_args.force_mh_ft_lr = True
        mace_args.heads = repr(
            {
                head: {
                    "train_file": str(bootstrap),
                    "valid_file": str(valid_file),
                    "test_file": str(test_file),
                    "E0s": repr(energy_offset),
                    "valid_fraction": hyperparams.valid_frac,
                }
                for head, bootstrap in multihead_files.items()
            }
        )
    elif head_files is not None:
        # Frozen-body MHC: several randomly initialised readout heads on
        # disjoint data slices sharing the foundation descriptors.  No pt_head,
        # no replay data, and multiheads_finetuning stays False.
        mace_args.multiheads_finetuning = False
        mace_args.heads = repr(
            {
                head: {
                    "train_file": str(slice_file),
                    "valid_file": str(valid_file),
                    "test_file": str(test_file),
                    "E0s": repr(energy_offset),
                    "valid_fraction": hyperparams.valid_frac,
                }
                for head, slice_file in head_files.items()
            }
        )

    args_path = run_dir / "run_config.json"
    args_path.write_text(
        json.dumps(
            {
                "run_name": run_name,
                "seed": seed,
                "scheduler_t0": scheduler_t0,
                "train_file": str(train_file),
                "valid_file": str(valid_file),
                "test_file": str(test_file),
                "multihead_heads": list(multihead_files or {}),
                "disjoint_heads": list(head_files or {}),
                "freeze": freeze,
                "foundation_filter_elements": foundation_filter_elements,
                "pt_train_file": options.pt_train_file
                if multihead_files is not None
                else None,
                "forces_weight": hyperparams.forces_weight,
                "energy_weight": hyperparams.energy_weight,
                "weight_decay": hyperparams.weight_decay,
                "patience": hyperparams.patience,
                "warm_start_readout": bool(warm_start_readout),
                "reinit_readout": bool(reinit_readout),
                "readout_from": str(readout_from) if readout_from is not None else None,
                "lr": hyperparams.lr,
                "max_num_epochs": hyperparams.max_num_epochs,
                "from_scratch": scratch,
                "foundation_model": mace_args.foundation_model,
                "architecture": scratch_architecture,
                "architecture_source": str(scratch_reference) if scratch else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nTraining {run_name} on {train_file}")
    global _TIMING_RUN
    _TIMING_RUN = run_name
    old_cwd = Path.cwd()
    try:
        os.chdir(run_dir)
        run(mace_args)
    finally:
        os.chdir(old_cwd)
        _TIMING_RUN = None
    config.write_config_train()

    model_path = run_dir / "models" / f"{run_name}.model"
    if not model_path.is_file():
        raise FileNotFoundError(f"MACE did not save the expected model: {model_path}")
    if not frozen:
        [log] = (run_dir / "results").glob("*_train.txt")
        check = training_check(mace_epoch_losses(log), hyperparams.forces_weight, _rmse_limit(options))
        (run_dir / "training_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
        print(f"[uq_compare] {run_name}: {training_check_text(check)}")
    return model_path


def _rmse_limit(options: argparse.Namespace) -> float | None:
    """``--train-rmse-limit`` in eV/A."""
    limit = getattr(options, "train_rmse_limit", None)
    return None if limit is None else limit / 1000.0


def _checkpoint_epoch(path: Path) -> int | None:
    match = re.search(r"_epoch-(\d+)(?:_swa)?\.pt$", path.name)
    return int(match.group(1)) if match else None


def _export_snapshot_models(
    run_dir: Path,
    run_name: str,
    final_model_path: Path,
    schedule: SnapshotSchedule,
) -> list[Path]:
    checkpoint_dir = run_dir / "checkpoints"
    checkpoints = [
        (epoch, path)
        for path in checkpoint_dir.glob("*.pt")
        if (epoch := _checkpoint_epoch(path)) is not None
    ]
    if not checkpoints:
        raise FileNotFoundError(f"No epoch checkpoints found in {checkpoint_dir}")

    model = torch.load(final_model_path, map_location="cpu", weights_only=False)
    exported_dir = run_dir / "snapshot_models"
    exported_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    used_epochs: set[int] = set()
    # Burn-in cycles are trained and discarded: no member may come from them.
    first_epoch = schedule.burn_in_cycles * schedule.cycle_epochs

    for target_epoch in schedule.member_epochs:
        # Collect at the END of each SGDR cycle (one epoch before the next
        # warm restart), where the LR is at its minimum and the member is
        # converged.  Even spacing across the run lands on the restart
        # boundaries and captures the loss-spiked, just-kicked model.
        candidates = [
            item
            for item in checkpoints
            if item[0] not in used_epochs and item[0] >= first_epoch
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No checkpoint after the burn-in (epoch >= {first_epoch}) is left "
                f"for the snapshot at epoch {target_epoch} in {checkpoint_dir}"
            )
        epoch, checkpoint_path = min(
            candidates, key=lambda item: abs(item[0] - target_epoch)
        )
        if epoch != target_epoch:
            print(
                f"[uq_compare] warning: no checkpoint at cycle end {target_epoch}; "
                f"using epoch {epoch}"
            )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        model_path = exported_dir / f"{run_name}_epoch_{epoch}.model"
        torch.save(model, model_path)
        used_epochs.add(epoch)
        exported.append(model_path)
        print(f"Exported snapshot at epoch {epoch}: {model_path}")
    return exported


def _cleanup_checkpoints(run_dir: Path) -> int:
    """Delete MACE checkpoint files after the exported models are written.

    Checkpoints store model *and* optimizer state and are overwritten/kept
    depending on MACE's flags, so a warm-restart run can leave hundreds of
    files. Only the exported ``.model`` files and the final model are needed
    downstream, so the checkpoint directory is removed.
    """
    checkpoint_dir = run_dir / "checkpoints"
    if not checkpoint_dir.is_dir():
        return 0
    removed = 0
    for path in checkpoint_dir.glob("*.pt"):
        path.unlink()
        removed += 1
    try:
        checkpoint_dir.rmdir()
    except OSError:
        pass
    if removed:
        print(f"Removed {removed} checkpoint file(s): {checkpoint_dir}")
    return removed


def _spearman_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None

    def ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        sorted_values = values[order]
        output = np.empty(len(values), dtype=float)
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and sorted_values[end] == sorted_values[start]:
                end += 1
            output[order[start:end]] = (start + end - 1) / 2 + 1
            start = end
        return output

    corr = np.corrcoef(ranks(left), ranks(right))[0, 1]
    return float(corr) if np.isfinite(corr) else None


def _pearson_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    corr = np.corrcoef(left, right)[0, 1]
    return float(corr) if np.isfinite(corr) else None


def _relative_log_likelihood(
    errors: np.ndarray, sigmas: np.ndarray, rmse: float
) -> float | None:
    """Relative log-likelihood of Kellner et al., as used in the MHC paper.

    Positive values mean the per-point sigma beats a constant-RMSE predictor;
    1 is the oracle sigma = |error|.  A small floor keeps exact zeros finite.
    """
    errors = np.asarray(errors, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    if errors.size == 0 or not np.isfinite(rmse) or rmse <= 0:
        return None
    sigma_squared = np.maximum(sigmas**2, 1e-24)
    nll = 0.5 * (errors**2 / sigma_squared + np.log(2 * np.pi * sigma_squared))
    nll_constant = 0.5 * (
        errors**2 / rmse**2 + np.log(2 * np.pi * rmse**2)
    )
    oracle_sigma = np.maximum(np.abs(errors), 1e-8)
    nll_oracle = 0.5 * (
        errors**2 / oracle_sigma**2 + np.log(2 * np.pi * oracle_sigma**2)
    )
    numerator = float(np.sum(nll - nll_constant))
    denominator = float(np.sum(nll_oracle - nll_constant))
    if denominator == 0 or not np.isfinite(denominator):
        return None
    return numerator / denominator


def _coverage(errors: np.ndarray, sigmas: np.ndarray, factor: float) -> float | None:
    errors = np.asarray(errors, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    if errors.size == 0:
        return None
    return float(
        np.mean(np.abs(errors) <= factor * np.abs(sigmas) * (1.0 + 1e-9) + 1e-12)
    )


def _summarize_subset(
    indices: list[int],
    energy_errors: np.ndarray,
    force_abs_errors: list[np.ndarray],
    force_frame_rmse: np.ndarray,
    force_uncertainty: np.ndarray,
) -> dict[str, Any]:
    if not indices:
        return {"n_frames": 0}
    energy = energy_errors[indices]
    components = np.concatenate([force_abs_errors[index].ravel() for index in indices])
    uncertainties = force_uncertainty[indices]
    frame_errors = force_frame_rmse[indices]
    # Atom-weighted squared error and component count per frame, so at 100%
    # coverage the risk-coverage RMSE equals the overall force RMSE.  Averaging
    # per-frame RMSEs instead would up-weight frames with few atoms.
    squared_error_sums = np.asarray(
        [float(np.sum(force_abs_errors[index] ** 2)) for index in indices]
    )
    component_counts = np.asarray(
        [force_abs_errors[index].size for index in indices], dtype=float
    )
    order = np.argsort(uncertainties)
    risk = {}
    for fraction in (0.1, 0.25, 0.5, 0.75, 1.0):
        selected_count = max(1, int(np.ceil(fraction * len(indices))))
        selected = order[:selected_count]
        risk[str(fraction)] = float(
            np.sqrt(
                squared_error_sums[selected].sum() / component_counts[selected].sum()
            )
        )
    return {
        "n_frames": len(indices),
        "energy_mae_mev_per_atom": float(np.mean(np.abs(energy)) * 1000),
        "energy_rmse_mev_per_atom": float(np.sqrt(np.mean(energy**2)) * 1000),
        "force_mae_ev_per_angstrom": float(np.mean(components)),
        "force_rmse_ev_per_angstrom": float(np.sqrt(np.mean(components**2))),
        "spearman_uncertainty_vs_force_error": _spearman_correlation(
            uncertainties, frame_errors
        ),
        "pearson_uncertainty_vs_force_error": _pearson_correlation(
            uncertainties, frame_errors
        ),
        "low_uncertainty_risk_coverage_force_rmse": risk,
    }


def _atom_level_correlation(
    metric: str,
    indices: list[int],
    atom_uncertainties: list[np.ndarray],
    atom_absolute_errors: list[np.ndarray],
) -> float | None:
    if not indices:
        return None
    uncertainty = np.concatenate([atom_uncertainties[index] for index in indices])
    error = np.concatenate([atom_absolute_errors[index] for index in indices])
    if metric == "spearman":
        return _spearman_correlation(uncertainty, error)
    if metric == "pearson":
        return _pearson_correlation(uncertainty, error)
    raise ValueError(f"Unknown correlation metric: {metric}")


def _evaluate_method(
    method: str,
    members: list[tuple[str, Path, str | None]],
    test_frames: list[Atoms],
    options: argparse.Namespace,
    output_dir: Path,
    calibration_frames: list[Atoms] | None = None,
) -> dict[str, Any]:
    member_energies: list[np.ndarray] = []
    member_forces: list[list[np.ndarray]] = []
    member_cal_energies: list[np.ndarray] = []
    member_cal_forces: list[list[np.ndarray]] = []

    calibration_frames = calibration_frames or []
    for member_name, model_path, head_name in members:
        calc_kwargs: dict[str, Any] = {
            "model_paths": [str(model_path)],
            "device": options.device,
            "default_dtype": options.dtype,
        }
        if head_name is not None:
            calc_kwargs["head"] = head_name
        calculator = MACECalculator(**calc_kwargs)
        energies: list[float] = []
        forces: list[np.ndarray] = []
        cal_energies: list[float] = []
        cal_forces: list[np.ndarray] = []
        for atoms in test_frames:
            prediction = atoms.copy()
            prediction.calc = calculator
            energies.append(float(prediction.get_potential_energy()))
            forces.append(np.asarray(prediction.get_forces(), dtype=float))
        for atoms in calibration_frames:
            prediction = atoms.copy()
            prediction.calc = calculator
            cal_energies.append(float(prediction.get_potential_energy()))
            cal_forces.append(np.asarray(prediction.get_forces(), dtype=float))
        member_energies.append(np.asarray(energies))
        member_forces.append(forces)
        if calibration_frames:
            member_cal_energies.append(np.asarray(cal_energies))
            member_cal_forces.append(cal_forces)
        del calculator
        if options.device == "cuda":
            torch.cuda.empty_cache()
        print(f"Evaluated {method} member {member_name}")

    energy_matrix = np.stack(member_energies, axis=0)
    force_means: list[np.ndarray] = []
    force_sigmas: list[np.ndarray] = []
    for index in range(len(test_frames)):
        predicted_forces = np.stack(
            [member[index] for member in member_forces], axis=0
        )
        force_means.append(np.mean(predicted_forces, axis=0))
        force_sigmas.append(np.std(predicted_forces, axis=0))
    calibration_inputs = None
    if calibration_frames and len(members) > 1:
        cal_energy_matrix = np.stack(member_cal_energies, axis=0)
        cal_force_means: list[np.ndarray] = []
        cal_force_sigmas: list[np.ndarray] = []
        for frame_index in range(len(calibration_frames)):
            stack = np.stack(
                [member[frame_index] for member in member_cal_forces], axis=0
            )
            cal_force_means.append(np.mean(stack, axis=0))
            cal_force_sigmas.append(np.std(stack, axis=0))
        calibration_inputs = {
            "frames": calibration_frames,
            "energy_mean": np.mean(cal_energy_matrix, axis=0),
            "energy_sigma": np.std(cal_energy_matrix, axis=0),
            "force_means": cal_force_means,
            "force_sigmas": cal_force_sigmas,
        }
    all_indices = list(range(len(test_frames)))
    member_metrics = []
    for member_index, (member_name, _, head_name) in enumerate(members):
        single_force_errors = [
            member_forces[member_index][index]
            - np.asarray(test_frames[index].arrays[FORCE_KEY], dtype=float)
            for index in all_indices
        ]
        single_energy_errors = np.asarray(
            [
                (member_energies[member_index][index] - float(atoms.info[ENERGY_KEY]))
                / len(atoms)
                for index, atoms in enumerate(test_frames)
            ]
        )
        member_metrics.append(
            {
                "member": member_name,
                "head": head_name,
                "energy_rmse_mev_per_atom": float(
                    np.sqrt(np.mean(single_energy_errors**2)) * 1000
                ),
                "force_rmse_ev_per_angstrom": float(
                    np.sqrt(
                        np.mean(
                            np.concatenate(
                                [error.ravel() for error in single_force_errors]
                            )
                            ** 2
                        )
                    )
                ),
            }
        )

    return _summarize_predictions(
        method,
        test_frames,
        output_dir,
        energy_mean=np.mean(energy_matrix, axis=0),
        energy_sigma=np.std(energy_matrix, axis=0),
        force_means=force_means,
        force_sigmas=force_sigmas,
        member_metrics=member_metrics,
        member_count=len(members),
        has_uncertainty=len(members) > 1,
        calibration_inputs=calibration_inputs,
    )


def _summarize_predictions(
    method: str,
    test_frames: list[Atoms],
    output_dir: Path,
    *,
    energy_mean: np.ndarray,
    energy_sigma: np.ndarray,
    force_means: list[np.ndarray],
    force_sigmas: list[np.ndarray],
    member_metrics: list[dict[str, Any]],
    member_count: int,
    has_uncertainty: bool,
    calibration_inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``{method}_predictions.csv``/``_atom_level.npz`` and summarise.

    ``energy_sigma`` (eV per frame) and ``force_sigmas`` (eV/A per component)
    are the method's uncertainties: the member standard deviation for an
    ensemble, the LLPR sigma for ``llpr``.  ``calibration_inputs`` holds the
    same quantities on the calibration frames.
    """
    energy_std_per_atom = energy_sigma / np.asarray(
        [len(atoms) for atoms in test_frames]
    )
    n_frames = len(test_frames)
    force_uncertainty = np.zeros(n_frames)
    force_frame_rmse = np.zeros(n_frames)
    energy_errors = np.zeros(n_frames)
    force_abs_errors: list[np.ndarray] = []
    force_signed_errors: list[np.ndarray] = []
    force_component_sigmas: list[np.ndarray] = []
    atom_uncertainties: list[np.ndarray] = []
    atom_absolute_errors: list[np.ndarray] = []
    groups: list[str] = []
    csv_path = output_dir / f"{method}_predictions.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "frame_index",
                "group",
                "n_atoms",
                "reference_energy_ev",
                "predicted_energy_mean_ev",
                "predicted_energy_std_ev_per_atom",
                "energy_abs_error_mev_per_atom",
                "force_rmse_ev_per_angstrom",
                "force_uncertainty_ev_per_angstrom",
            ),
        )
        writer.writeheader()
        for index, atoms in enumerate(test_frames):
            mean_forces = force_means[index]
            component_std = force_sigmas[index]
            force_uncertainty[index] = float(np.sqrt(np.mean(component_std**2)))
            ref_forces = np.asarray(atoms.arrays[FORCE_KEY], dtype=float)
            frame_force_error = mean_forces - ref_forces
            force_abs_errors.append(np.abs(frame_force_error))
            force_signed_errors.append(frame_force_error)
            force_component_sigmas.append(component_std)
            # Per-atom sigma as in the MHC paper (Eq. 4): mean over the three
            # force components of the per-component committee std.
            atom_uncertainties.append(np.mean(component_std, axis=1))
            atom_absolute_errors.append(np.mean(np.abs(frame_force_error), axis=1))
            force_frame_rmse[index] = float(np.sqrt(np.mean(frame_force_error**2)))
            ref_energy = float(atoms.info[ENERGY_KEY])
            energy_errors[index] = (energy_mean[index] - ref_energy) / len(atoms)
            group = str(atoms.info.get("config_type", "unknown"))
            groups.append(group)
            writer.writerow(
                {
                    "frame_index": index,
                    "group": group,
                    "n_atoms": len(atoms),
                    "reference_energy_ev": ref_energy,
                    "predicted_energy_mean_ev": energy_mean[index],
                    "predicted_energy_std_ev_per_atom": (energy_std_per_atom[index]),
                    "energy_abs_error_mev_per_atom": (abs(energy_errors[index]) * 1000),
                    "force_rmse_ev_per_angstrom": force_frame_rmse[index],
                    "force_uncertainty_ev_per_angstrom": (force_uncertainty[index]),
                }
            )

    all_indices = list(range(n_frames))
    group_indices = {
        group: [index for index, value in enumerate(groups) if value == group]
        for group in sorted(set(groups))
    }
    by_group = {
        group: _summarize_subset(
            indices,
            energy_errors,
            force_abs_errors,
            force_frame_rmse,
            force_uncertainty,
        )
        for group, indices in group_indices.items()
    }
    for group, indices in group_indices.items():
        by_group[group]["atom_level_spearman_uncertainty_vs_force_error"] = (
            _atom_level_correlation(
                "spearman", indices, atom_uncertainties, atom_absolute_errors
            )
        )
        by_group[group]["atom_level_pearson_uncertainty_vs_force_error"] = (
            _atom_level_correlation(
                "pearson", indices, atom_uncertainties, atom_absolute_errors
            )
        )

    calibration = None
    if calibration_inputs is not None:
        calibration_frames = calibration_inputs["frames"]
        atom_counts = np.asarray([len(atoms) for atoms in calibration_frames])
        cal_energy_std = calibration_inputs["energy_sigma"] / atom_counts
        cal_energy_error = (
            calibration_inputs["energy_mean"]
            - np.asarray(
                [float(atoms.info[ENERGY_KEY]) for atoms in calibration_frames]
            )
        ) / atom_counts
        alpha_energy = float(
            np.sqrt(np.mean(cal_energy_error**2 / (cal_energy_std**2 + 1e-12)))
        )
        force_ratio_sum = 0.0
        force_square_sum = 0.0
        component_count = 0
        for frame_index, atoms in enumerate(calibration_frames):
            sigma = calibration_inputs["force_sigmas"][frame_index]
            error = calibration_inputs["force_means"][frame_index] - np.asarray(
                atoms.arrays[FORCE_KEY], dtype=float
            )
            force_ratio_sum += float(np.sum(error**2 / (sigma**2 + 1e-12)))
            force_square_sum += float(np.sum(error**2))
            component_count += error.size
        calibration_force_rmse = float(np.sqrt(force_square_sum / component_count))
        calibration = {
            "n_frames": len(calibration_frames),
            "alpha_force": float(np.sqrt(force_ratio_sum / component_count)),
            "baseline_force_rmse_ev_per_angstrom": calibration_force_rmse,
            "alpha_energy": alpha_energy,
            "definition": (
                "alpha^2 = mean((prediction - reference)^2 / disagreement^2) "
                "on the calibration frames"
            ),
        }
    summary = {
        "method": method,
        "member_count": member_count,
        "prediction_file": str(csv_path),
        "overall": _summarize_subset(
            all_indices,
            energy_errors,
            force_abs_errors,
            force_frame_rmse,
            force_uncertainty,
        ),
        "by_group": by_group,
        "atom_level_spearman_uncertainty_vs_force_error": _atom_level_correlation(
            "spearman", all_indices, atom_uncertainties, atom_absolute_errors
        ),
        "atom_level_pearson_uncertainty_vs_force_error": _atom_level_correlation(
            "pearson", all_indices, atom_uncertainties, atom_absolute_errors
        ),
        "calibration": calibration,
        "member_accuracy": member_metrics,
    }
    if calibration is not None:
        alpha_force = float(calibration["alpha_force"])
        alpha_energy = float(calibration["alpha_energy"])

        def _add_calibration_metrics(
            subset: dict[str, Any], indices: list[int]
        ) -> None:
            signed_errors = np.concatenate(
                [force_signed_errors[index].ravel() for index in indices]
            )
            scaled_sigmas = np.concatenate(
                [force_component_sigmas[index].ravel() for index in indices]
            ) * alpha_force
            subset["rll_force"] = _relative_log_likelihood(
                signed_errors,
                scaled_sigmas,
                calibration_force_rmse,
            )
            subset["coverage_1sigma_force"] = _coverage(
                signed_errors, scaled_sigmas, 1.0
            )
            subset["coverage_2sigma_force"] = _coverage(
                signed_errors, scaled_sigmas, 2.0
            )
            energy_sigmas = energy_std_per_atom[indices] * alpha_energy
            subset["coverage_1sigma_energy"] = _coverage(
                energy_errors[indices], energy_sigmas, 1.0
            )
            subset["coverage_2sigma_energy"] = _coverage(
                energy_errors[indices], energy_sigmas, 2.0
            )

        _add_calibration_metrics(summary["overall"], all_indices)
        for group, indices in group_indices.items():
            _add_calibration_metrics(summary["by_group"][group], indices)
        calibration.update(
            {
                "rll_force": summary["overall"]["rll_force"],
                "coverage_1sigma_force": summary["overall"][
                    "coverage_1sigma_force"
                ],
                "coverage_2sigma_force": summary["overall"][
                    "coverage_2sigma_force"
                ],
                "coverage_1sigma_energy": summary["overall"][
                    "coverage_1sigma_energy"
                ],
                "coverage_2sigma_energy": summary["overall"][
                    "coverage_2sigma_energy"
                ],
            }
        )
    if not has_uncertainty:
        # A single point estimate has no disagreement, so ranking metrics are
        # undefined rather than zero.
        summary["overall"]["low_uncertainty_risk_coverage_force_rmse"] = None
        for group_summary in summary["by_group"].values():
            group_summary["low_uncertainty_risk_coverage_force_rmse"] = None

    atom_level_path = output_dir / f"{method}_atom_level.npz"
    np.savez_compressed(
        atom_level_path,
        sigma=np.concatenate(atom_uncertainties),
        abs_error=np.concatenate(atom_absolute_errors),
        frame_index=np.concatenate(
            [
                np.full(len(values), index, dtype=np.int32)
                for index, values in enumerate(atom_uncertainties)
            ]
        ),
        group=np.concatenate(
            [
                np.full(len(values), groups[index])
                for index, values in enumerate(atom_uncertainties)
            ]
        ),
    )
    summary["atom_level_file"] = str(atom_level_path)
    return summary


def _load_prior_summaries(paths: list[Path]) -> dict[str, Any]:
    """Load method summaries produced by an earlier run of this script."""
    imported: dict[str, Any] = {}
    for path in paths:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"--include-summary file not found: {resolved}")
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not payload:
            raise ValueError(f"Expected a non-empty method mapping in {resolved}")
        for method, summary in payload.items():
            if method in imported:
                print(f"Skipping duplicate imported method {method} from {resolved}")
                continue
            if not isinstance(summary, dict):
                raise ValueError(f"Malformed summary for {method} in {resolved}")
            entry = deepcopy(summary)
            entry["imported_from"] = str(resolved)
            imported[method] = entry
            print(f"Imported method {method} from {resolved}")
    return imported


def _remove_run_directory(run_root: Path, base_dir: Path) -> None:
    resolved_root = run_root.resolve()
    resolved_base = base_dir.resolve()
    if resolved_root == resolved_base or resolved_base not in resolved_root.parents:
        raise ValueError(
            f"Refusing to remove {resolved_root}: it is not a child of {resolved_base}"
        )
    print(f"Removing existing run directory: {resolved_root}")
    shutil.rmtree(resolved_root)


def _smoke_check_mhc(
    model_path: Path,
    head_names: list[str],
    test_frames: list[Atoms],
    options: argparse.Namespace,
) -> dict[str, Any]:
    """Fail fast if the frozen-body heads are missing, identical, or unreadable."""
    from itertools import combinations

    forces: dict[str, list[np.ndarray]] = {}
    available: list[str] = []
    for head in head_names:
        calculator = MACECalculator(
            model_paths=[str(model_path)],
            device=options.device,
            default_dtype=options.dtype,
            head=head,
        )
        available = list(getattr(calculator, "available_heads", []))
        if sorted(available) != sorted(head_names):
            raise RuntimeError(
                f"Model heads {available} do not match expected {head_names}"
            )
        per_frame: list[np.ndarray] = []
        for atoms in test_frames:
            prediction = atoms.copy()
            prediction.calc = calculator
            per_frame.append(np.asarray(prediction.get_forces(), dtype=float))
        forces[head] = per_frame
        del calculator
        if options.device == "cuda":
            torch.cuda.empty_cache()

    if not all(np.isfinite(frame).all() for frames in forces.values() for frame in frames):
        raise RuntimeError("Frozen-head predictions contain non-finite forces")

    spreads = {}
    for left, right in combinations(head_names, 2):
        per_frame_rms = [
            float(np.sqrt(np.mean((left_force - right_force) ** 2)))
            for left_force, right_force in zip(forces[left], forces[right])
        ]
        spreads[f"{left}|{right}"] = float(np.mean(per_frame_rms))
    min_spread = min(spreads.values())
    rms_force = float(
        np.sqrt(
            np.mean(
                [np.mean(frame**2) for frames in forces.values() for frame in frames]
            )
        )
    )
    if min_spread <= 1e-8:
        raise RuntimeError(
            "Frozen-body heads produce identical forces; check that "
            "foundation_filter_elements=False and the heads are independent"
        )
    result = {
        "heads": head_names,
        "n_frames": len(test_frames),
        "pairwise_force_rms_difference": spreads,
        "min_pairwise_force_rms_difference": min_spread,
        "relative_to_rms_force": min_spread / rms_force if rms_force else None,
    }
    relative = result["relative_to_rms_force"]
    relative_text = f"{relative:.3e}" if relative is not None else "n/a"
    print(
        "[uq_compare] smoke check passed: heads differ, min pairwise force RMS "
        f"difference {min_spread:.6f} eV/A (relative {relative_text})"
    )
    return result



def _learning_gate(
    run_dir: Path,
    run_name: str,
    min_drop: float = SMOKE_LEARNING_DROP,
    max_head_worsen: float = 0.10,
    max_final_rmse: float | None = None,
) -> dict[str, Any]:
    """Check that training actually improves validation force RMSE.

    The lif_uq_mhc_001 run passed every structural check and still trained the
    readouts to be worse than their initialisation: energy fell while force
    error rose.  A smoke run that only checks head diversity cannot catch that,
    so this gate reads the per-epoch validation log and aborts if the mean
    force error does not fall by ``min_drop`` or if any head gets materially
    worse.
    """

    matches = sorted((run_dir / "results").glob(f"{run_name}*_train.txt"))
    if not matches:
        raise RuntimeError(
            f"learning gate: no training log matching {run_name}*_train.txt "
            f"under {run_dir / 'results'}"
        )
    path = matches[0]
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("{")
    ]
    evals = [
        record
        for record in records
        if record.get("mode") == "eval"
        and record.get("head") is not None
        and "rmse_f" in record
    ]
    if not evals:
        raise RuntimeError(f"learning gate: no eval records with rmse_f in {path}")

    by_head: dict[str, list[dict[str, Any]]] = {}
    for record in evals:
        by_head.setdefault(str(record["head"]), []).append(record)

    per_head: dict[str, dict[str, float]] = {}
    for head, head_records in by_head.items():
        head_records.sort(
            key=lambda item: item.get("epoch")
            if isinstance(item.get("epoch"), int)
            else -1
        )
        forces = [float(item["rmse_f"]) for item in head_records]
        first, last, best = forces[0], forces[-1], min(forces)
        per_head[head] = {
            "first_rmse_f": first,
            "last_rmse_f": last,
            "best_rmse_f": best,
            "relative_drop": (first - last) / first if first > 0 else 0.0,
            "last_over_best": last / best if best > 0 else float("inf"),
        }

    drops = [item["relative_drop"] for item in per_head.values()]
    regressions = [item["last_over_best"] for item in per_head.values()]
    mean_drop = float(np.mean(drops))
    worst = float(min(drops))
    worst_regression = float(max(regressions))
    start_rmse = float(np.mean([item["first_rmse_f"] for item in per_head.values()]))
    final_rmse = float(np.mean([item["last_rmse_f"] for item in per_head.values()]))
    # A warm-started probe can begin at foundation quality; demanding another
    # 10% there would fail a correct run.  Require the drop only when the arm
    # starts away from the zero-shot accuracy scale.
    required_drop = 0.0 if start_rmse <= SMOKE_ALREADY_GOOD_RMSE else min_drop
    passed = (
        mean_drop >= required_drop
        and worst >= -max_head_worsen
        and worst_regression <= 1.0 + SMOKE_MAX_REGRESSION_FROM_BEST
        and (max_final_rmse is None or final_rmse <= max_final_rmse)
    )
    result = {
        "run": run_name,
        "epochs": max(
            item.get("epoch")
            for item in evals
            if isinstance(item.get("epoch"), int)
        ),
        "mean_relative_drop": mean_drop,
        "worst_relative_drop": worst,
        "worst_last_over_best": worst_regression,
        "per_head": per_head,
        "start_force_rmse": start_rmse,
        "final_force_rmse": final_rmse,
        "max_final_rmse": max_final_rmse,
        "required_drop": required_drop,
        "min_required_drop": min_drop,
        "max_allowed_head_worsening": max_head_worsen,
        "max_allowed_regression_from_best": SMOKE_MAX_REGRESSION_FROM_BEST,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(
            f"learning gate failed for {run_name}: validation force RMSE did "
            f"not improve or drifted above its best value (mean drop "
            f"{mean_drop:.1%}, worst {worst:.1%}, worst last/best "
            f"{worst_regression:.2f}; required mean >= {required_drop:.0%}, worst "
            f">= {-max_head_worsen:.0%}, last/best <= "
            f"{1.0 + SMOKE_MAX_REGRESSION_FROM_BEST:.2f}, final <= "
            f"{max_final_rmse if max_final_rmse is not None else 'n/a'}). "
            f"Per head: "
            f"{per_head}. Check the force/energy loss weights and early "
            "stopping."
        )
    print(
        f"[uq_compare] learning gate passed for {run_name}: mean validation "
        f"force RMSE drop {mean_drop:.1%}, worst head {worst:.1%}"
    )
    return result

@contextlib.contextmanager
def _skip_mace_optimisation():
    """Run MACE's ``run_train`` without its optimisation loop.

    Used to build the shallow-ensemble starting model through the same
    ``configure_model`` path (and frozen-body checks) as the MHC arm; the
    saved model is the randomly initialised multi-head model.
    """
    original = mace_run_train.tools.train
    mace_run_train.tools.train = lambda *args, **kwargs: None
    try:
        yield
    finally:
        mace_run_train.tools.train = original


def _train_shallow_nll_arm(
    options: argparse.Namespace,
    run_root: Path,
    train_file: Path,
    valid_file: Path,
    test_file: Path,
    epochs: int,
) -> tuple[list[tuple[str, Path, str | None]], dict[str, Any]]:
    """Frozen body + K random readout heads, trained jointly with a force NLL."""
    head_names = [
        SHALLOW_HEAD_TEMPLATE.format(index=index)
        for index in range(options.shallow_heads)
    ]
    name = "shallow_nll"
    arm_dir = run_root / name
    started = time.perf_counter()
    head_files = {head: train_file for head in head_names}
    lr = options.learning_rate if options.learning_rate is not None else FROZEN_LEARNING_RATE
    warmup_trainer = getattr(options, "shallow_warmup_trainer", "own")
    warmup_record: dict[str, Any] = {"trainer": warmup_trainer}
    if warmup_trainer == "mace":
        # MACE's trainer fits the heads exactly as it fits the MHC heads (same
        # loss, optimiser, batch size and cosine), but every head sees every
        # frame. The run sits next to the arm so the convergence check screens
        # it like any MACE fine-tune.
        warmup_epochs = min(epochs, int(round(options.shallow_warmup_fraction * epochs)))
        nll_epochs = epochs - warmup_epochs
        if warmup_epochs < 1 or nll_epochs < 1:
            raise SystemExit(
                f"--shallow-warmup-trainer mace needs at least one warm-up and one NLL "
                f"epoch; got {warmup_epochs} and {nll_epochs} of {epochs}"
            )
        warmup_name = f"{name}_warmup"
        warmup_dir = run_root / warmup_name
        init_model = _run_training(
            options,
            warmup_name,
            warmup_dir,
            train_file,
            valid_file,
            test_file,
            options.seeds[0],
            warmup_epochs,
            head_files=head_files,
            freeze=FROZEN_BODY_LAYERS,
            foundation_filter_elements=False,
            epochs=warmup_epochs,
        )
        _cleanup_checkpoints(warmup_dir)
        arm_dir.mkdir(parents=True, exist_ok=True)  # the own path gets it from its init run
        warmup_record.update({"epochs": warmup_epochs, "run": warmup_name, "model": str(init_model),
                              "seconds": time.perf_counter() - started})
        config_epochs, config_fraction, config_lr = nll_epochs, 0.0, options.shallow_nll_lr or lr
        restart = False
        loss = ("MACE force loss warm-up of every head (the MHC recipe on shared data), "
                "then Gaussian NLL of force components")
    else:
        with _skip_mace_optimisation():
            init_model = _run_training(
                options,
                f"{name}_init",
                arm_dir / "init",
                train_file,
                valid_file,
                test_file,
                options.seeds[0],
                epochs,
                head_files=head_files,
                freeze=FROZEN_BODY_LAYERS,
                foundation_filter_elements=False,
                epochs=epochs,
            )
        _cleanup_checkpoints(arm_dir / "init")
        config_epochs, config_fraction, config_lr = epochs, options.shallow_warmup_fraction, lr
        restart = getattr(options, "shallow_nll_restart", False)
        loss = "per-head force MSE warm-up, then Gaussian NLL of force components"
    config = ShallowConfig(
        epochs=config_epochs,
        warmup_fraction=config_fraction,
        lr=config_lr,
        batch_size=options.batch_size,
        eps=NLL_VARIANCE_EPS,
        patience=options.shallow_patience,
        seed=options.seeds[0],
        validate_each_epoch=getattr(options, "validation", "epoch") == "epoch",
        heads_per_pass=getattr(options, "shallow_heads_per_pass", 0) or None,
        nll_restart=restart,
        nll_lr=getattr(options, "shallow_nll_lr", None),
    )
    model_path = arm_dir / "models" / f"{name}.model"
    record = train_shallow_ensemble(
        init_model,
        _read_frames(train_file),
        _read_frames(valid_file),
        model_path,
        config,
        device=options.device,
        dtype=options.dtype,
        log_path=arm_dir / "shallow_nll_train.jsonl",
    )
    record.update(
        {
            "name": name,
            "arm": "shallow-nll",
            "seconds": time.perf_counter() - started,
            "init_model": str(init_model),
            "freeze": FROZEN_BODY_LAYERS,
            "foundation_filter_elements": False,
            "energy_weight": 0.0,
            "warmup": warmup_record,
            "loss": loss,
        }
    )
    (arm_dir / "shallow_nll_record.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    return [(head, model_path, head) for head in head_names], record


def _fit_llpr_arm(
    options: argparse.Namespace,
    run_root: Path,
    model_path: Path,
    head: str | None,
    train_frames: list[Atoms],
    calibration_frames: list[Atoms],
) -> dict[str, Any]:
    arm_dir = run_root / "llpr"
    started = time.perf_counter()
    record = llpr_lib.fit_llpr(
        model_path,
        head,
        train_frames,
        calibration_frames,
        arm_dir / "llpr_covariance.npz",
        device=options.device,
        dtype=options.dtype,
        energy_weight=options.llpr_energy_weight,
        max_train_frames=options.llpr_max_train_frames,
        seed=options.split_seed,
    )
    record.update(
        {
            "name": "llpr",
            "arm": "llpr",
            "model": str(model_path),
            "head": head,
            "seconds": time.perf_counter() - started,
        }
    )
    (arm_dir / "llpr_record.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    return record


def _evaluate_llpr(
    method: str,
    model_path: Path,
    head: str | None,
    covariance_file: Path,
    test_frames: list[Atoms],
    options: argparse.Namespace,
    output_dir: Path,
    calibration_frames: list[Atoms] | None = None,
) -> dict[str, Any]:
    """Point prediction of the probe with LLPR sigmas, in the ensemble format."""
    test = llpr_lib.predict(
        model_path, head, covariance_file, test_frames, options.device, options.dtype
    )
    calibration_inputs = None
    if calibration_frames:
        cal = llpr_lib.predict(
            model_path, head, covariance_file, calibration_frames,
            options.device, options.dtype,
        )
        calibration_inputs = {
            "frames": calibration_frames,
            "energy_mean": np.asarray([item["energy"] for item in cal]),
            "energy_sigma": np.asarray([item["energy_sigma"] for item in cal]),
            "force_means": [item["forces"] for item in cal],
            "force_sigmas": [item["force_sigma"] for item in cal],
        }
    energies = np.asarray([item["energy"] for item in test])
    force_errors = np.concatenate(
        [
            (item["forces"] - np.asarray(atoms.arrays[FORCE_KEY], dtype=float)).ravel()
            for item, atoms in zip(test, test_frames)
        ]
    )
    energy_errors = np.asarray(
        [
            (item["energy"] - float(atoms.info[ENERGY_KEY])) / len(atoms)
            for item, atoms in zip(test, test_frames)
        ]
    )
    member_metrics = [
        {
            "member": "llpr_model",
            "head": head,
            "energy_rmse_mev_per_atom": float(np.sqrt(np.mean(energy_errors**2)) * 1000),
            "force_rmse_ev_per_angstrom": float(np.sqrt(np.mean(force_errors**2))),
        }
    ]
    summary = _summarize_predictions(
        method,
        test_frames,
        output_dir,
        energy_mean=energies,
        energy_sigma=np.asarray([item["energy_sigma"] for item in test]),
        force_means=[item["forces"] for item in test],
        force_sigmas=[item["force_sigma"] for item in test],
        member_metrics=member_metrics,
        member_count=1,
        has_uncertainty=True,
        calibration_inputs=calibration_inputs,
    )
    summary["uncertainty_source"] = (
        "LLPR sigma (already calibrated: alpha, varsigma fitted on the "
        "calibration NLL), not member disagreement"
    )
    summary["covariance_file"] = str(covariance_file)
    return summary


ENSEMBLE_ARM_METHODS = {
    "committee": "independent_committee",
    "committee-reinit": "reinit_committee",
    "committee-forcefirst": "forcefirst_committee",
    "committee-scratch": "scratch_committee",
    "snapshots": "warm_snapshots",
    "multihead-bootstrap": "multihead_bootstrap",
    "mhc": "frozen_mhc",
    "frozen-probe": "frozen_probe",
    "shallow-nll": "shallow_nll",
}


# arm -> member name template, readout re-initialised
COMMITTEE_ARMS = {
    "committee": ("independent_seed_{seed}", False),
    "committee-reinit": ("reinit_seed_{seed}", True),
    # ADR-0009 ablation (trigger of 2026-12-03): the random readout first trains
    # on the frozen body with forces only (the probe recipe), then the member
    # fine-tunes in full exactly as committee-reinit.
    "committee-forcefirst": ("forcefirst_seed_{seed}", True),
    # Exploratory reference (owner, 2026-12-07; outside the pre-registered
    # family): the foundation's architecture trained from random weights.
    "committee-scratch": ("scratch_seed_{seed}", False),
}
FORCE_FIRST_ARM = "committee-forcefirst"
SCRATCH_ARM = "committee-scratch"
RULE3_CONTROL = (
    "ADR-0009 rule 3 control: the committee's first member alone, retrained with "
    "twice the epochs of the arm that failed the loss screen"
)


def _control_record(options: argparse.Namespace, arm: str, name: str, seed: int) -> dict[str, Any]:
    """What the manifests record about a ``--first-member-only`` member (rule 3)."""
    record: dict[str, Any] = {
        "rule": 3,
        "description": RULE3_CONTROL,
        "first_member_only": True,
        "member": name,
        "seed": seed,
        "epochs": options.scratch_epochs if arm == SCRATCH_ARM else options.epochs,
    }
    if arm == SCRATCH_ARM:
        record["lr"] = options.scratch_lr
    return record


def _ensure_foundation_model(options: argparse.Namespace, train_file: Path, valid_file: Path) -> Path:
    """Path of the foundation checkpoint, downloaded first if it is missing."""
    path = MODEL_REGISTRY[options.model_key].path
    if not path.exists():
        Mace_TrainerConfig(
            model_key=options.model_key,
            device=options.device,
            dtype=options.dtype,
            hyperparams=_make_hyperparams(options, train_file, valid_file),
            metadata=MaceTrainingMetadata(experiment_name="foundation_download", seed=0),
        )
    return path


def _train_committee(
    options: argparse.Namespace,
    run_root: Path,
    arm: str,
    train_frames: list[Atoms],
    train_file: Path,
    valid_file: Path,
    test_file: Path,
) -> tuple[list[tuple[str, Path, str | None]], list[dict[str, Any]]]:
    """Full fine-tunes, one per seed (at least three), each on its own block bootstrap.

    ``committee-reinit`` differs from ``committee`` only in the readout: each
    member's is drawn from its seed instead of copied from the foundation. The
    bootstrap draws depend only on the seeds, so every committee arm resamples
    alike. ``committee-scratch`` trains the foundation's architecture from the
    member seed's random weights, with ``--scratch-lr`` for ``--scratch-epochs``.

    Each member's draw is ``np.random.default_rng(seed)`` over the training
    frames alone (``_make_bootstrap_files``), and its name and recipe depend
    only on the seed, so with ``--first-member-only`` and the first seed of a
    seed set the one member trained is that committee's first member; its
    record then carries ``control`` (rule 3).
    """
    template, reinit = COMMITTEE_ARMS[arm]
    if getattr(options, "first_member_only", False) and len(options.seeds) != 1:
        raise ValueError("--first-member-only trains one member: pass exactly one seed")
    scratch = arm == SCRATCH_ARM
    architecture: dict[str, Any] | None = None
    reference: Path | None = None
    if scratch:
        reference = _ensure_foundation_model(options, train_file, valid_file)
        foundation = torch.load(str(reference), map_location="cpu", weights_only=False)
        architecture = _foundation_architecture(foundation)
        del foundation
        print(f"[uq_compare] committee-scratch: architecture of {reference.name}: {json.dumps(architecture)}")
    bootstrap: dict[str, Path] = {}
    if options.bootstrap_committee:
        bootstrap = _make_bootstrap_files(
            train_frames,
            run_root / f"{arm.replace('-', '_')}_bootstrap_data",
            options.seeds,
            options.bootstrap_block_size,
            names=[f"committee_seed_{seed}" for seed in options.seeds],
        )
    members: list[tuple[str, Path, str | None]] = []
    records: list[dict[str, Any]] = []
    for seed in options.seeds:
        name = template.format(seed=seed)
        run_dir = run_root / name
        member_train_file = bootstrap[f"committee_seed_{seed}"] if options.bootstrap_committee else train_file
        started = time.perf_counter()
        phase1: dict[str, Any] | None = None
        if arm == FORCE_FIRST_ARM:
            phase1_name = f"forcefirst_probe_seed_{seed}"
            phase1_dir = run_root / phase1_name
            phase1_epochs = options.smoke_epochs if getattr(options, "smoke_test", False) else options.probe_epochs
            phase1_model = _run_training(
                options,
                phase1_name,
                phase1_dir,
                member_train_file,
                valid_file,
                test_file,
                seed,
                phase1_epochs,
                freeze=FROZEN_BODY_LAYERS,
                foundation_filter_elements=False,
                epochs=phase1_epochs,
            )
            _cleanup_checkpoints(phase1_dir)
            phase1 = {"name": phase1_name, "model": str(phase1_model), "epochs": phase1_epochs,
                      "seconds": time.perf_counter() - started}
        if scratch:
            model_path = _run_training(
                options,
                name,
                run_dir,
                member_train_file,
                valid_file,
                test_file,
                seed,
                options.scratch_epochs,
                epochs=options.scratch_epochs,
                scratch_architecture=architecture,
                scratch_reference=reference,
            )
        else:
            model_path = _run_training(
                options,
                name,
                run_dir,
                member_train_file,
                valid_file,
                test_file,
                seed,
                options.epochs,
                reinit_readout=reinit,
                readout_from=Path(phase1["model"]) if phase1 else None,
            )
        elapsed = time.perf_counter() - started
        _cleanup_checkpoints(run_dir)
        check_file = run_dir / "training_check.json"
        if seed == options.seeds[0] and len(options.seeds) > 1 and check_file.is_file() \
                and not json.loads(check_file.read_text(encoding="utf-8"))["passed"]:
            raise RuntimeError(
                f"{arm}: the first member fails the training check (ADR-0009, 2027-01-01), so the recipe does not fit "
                f"its own data; the other {len(options.seeds) - 1} members are not trained. See {check_file}"
            )
        members.append((name, model_path, None))
        if scratch:
            readout_init = "random (member seed), as every other tensor"
        elif phase1:
            readout_init = f"force-only pre-training on the frozen body ({phase1['epochs']} epochs, probe recipe)"
        else:
            readout_init = "random (member seed)" if reinit else "foundation"
        record = {
            "name": name,
            "arm": arm,
            "seconds": elapsed,
            "model": str(model_path),
            "train_file": str(member_train_file),
            "readout_init": readout_init,
        }
        if scratch:
            initial = json.loads((run_dir / "initial_weights.json").read_text(encoding="utf-8"))
            record.update({
                "from_scratch": True,
                "foundation_model": None,
                "architecture_source": str(reference),
                "architecture": architecture,
                "lr": options.scratch_lr,
                "epochs": options.scratch_epochs,
                "initial_weights_sha256": initial["initial_weights_sha256"],
                "atomic_numbers": initial["atomic_numbers"],
                "avg_num_neighbors": initial["avg_num_neighbors"],
                "scale": initial["scale"],
                "shift": initial["shift"],
                "n_parameters": initial["n_parameters"],
            })
        if reinit:
            record["initial_readout_sha256"] = json.loads(
                (run_dir / "initial_readout.json").read_text(encoding="utf-8")
            )["readout_sha256"]
        if phase1:
            record["phase1"] = phase1
            record["phase1_readout_sha256"] = json.loads(
                (run_dir / "force_first_readout.json").read_text(encoding="utf-8")
            )["readout_sha256"]
        if getattr(options, "first_member_only", False):
            record["control"] = _control_record(options, arm, name, seed)
        records.append(record)
    if reinit:
        fingerprints = [record["initial_readout_sha256"] for record in records]
        if len(set(fingerprints)) != len(fingerprints):
            raise RuntimeError("committee-reinit: two members started from the same readout")
    if scratch:
        fingerprints = [record["initial_weights_sha256"] for record in records]
        if len(set(fingerprints)) != len(fingerprints):
            raise RuntimeError("committee-scratch: two members started from identical weights")
    return members, records


def _relative_to(path: Path, root: Path) -> str:
    return os.path.relpath(Path(path).resolve(), root.resolve())


def _write_arms_manifest(
    run_root: Path,
    methods: dict[str, list[tuple[str, Path, str | None]]],
    llpr_entry: dict[str, Any] | None,
    foundation_model: Path | None = None,
    controls: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Describe every trained arm so a separate evaluator can reload it.

    Paths are relative to ``run_root``.  ``head: null`` means the model's only
    head (pass no ``head=`` to ``MACECalculator``). ``controls`` maps a
    committee arm trained with ``--first-member-only`` to its rule-3 record;
    such an arm gets ``first_member_only: true`` and ``control``, which
    ``mlpdft.uq_evaluate`` reads to score its one member.
    """
    arms: dict[str, Any] = {}
    for arm, method in ENSEMBLE_ARM_METHODS.items():
        if method not in methods:
            continue
        arms[arm] = {
            "kind": "ensemble",
            "method": method,
            "from_scratch": arm == SCRATCH_ARM,
            "members": [
                {"name": name, "model_path": _relative_to(path, run_root), "head": head}
                for name, path, head in methods[method]
            ],
        }
        if controls and arm in controls:
            arms[arm].update({"first_member_only": True, "control": controls[arm]})
    if llpr_entry is not None:
        arms["llpr"] = {
            "kind": "llpr",
            "method": "llpr",
            "model_path": _relative_to(llpr_entry["model"], run_root),
            "head": llpr_entry["head"],
            "covariance": _relative_to(llpr_entry["covariance_file"], run_root),
            "predict": "mlpdft.llpr.predict_force_sigma(model_path, head, covariance, frames)",
        }
    manifest = {
        "format_version": 1,
        "paths_relative_to": "run directory (this file's folder)",
        "foundation_model": str(foundation_model) if foundation_model else None,
        "arms": arms,
    }
    path = run_root / "arms_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def main() -> None:
    options = parse_args()
    resolve_seeds(options)
    try:
        arms = parse_arms(options.arms, smoke_test=options.smoke_test)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    options.run_id = options.run_id or (
        "lif_uq_mhc_smoke" if options.smoke_test else DEFAULT_RUN_ID
    )
    if options.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available on this node")
    # Full float32 matmuls: TF32 would add ~1e-3 relative error, comparable to
    # the spread between heads that the UQ arms measure.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if options.llpr_jacobian_chunk < 1:
        raise SystemExit("--llpr-jacobian-chunk must be at least 1")
    if options.scratch_epochs < 1 or not options.scratch_lr > 0:
        raise SystemExit("--scratch-epochs must be at least 1 and --scratch-lr positive")
    llpr_lib.JACOBIAN_CHUNK = options.llpr_jacobian_chunk
    print(f"UQ run '{options.run_id}': arms = {','.join(arms)}")
    print(
        f"[uq_compare] dtype={options.dtype}, validation={options.validation}, "
        f"epochs: full={options.epochs}, mhc={options.mhc_epochs}, "
        f"probe={options.probe_epochs}, shallow={options.shallow_epochs}, "
        f"scratch={options.scratch_epochs} (lr {options.scratch_lr:g}); "
        f"llpr jacobian chunk={options.llpr_jacobian_chunk}"
    )
    if options.warm_start_readout and "frozen-probe" not in arms:
        raise SystemExit("--warm-start-readout requires the frozen-probe arm")
    if options.warm_start_readout and options.energy_weight not in (None, 0.0):
        raise SystemExit(
            "--warm-start-readout is force-only: pass --energy-weight 0. The "
            "foundation readout uses a different E0 reference from the QE data."
        )
    if options.foundation_file is not None:
        start = options.foundation_file.expanduser().resolve()
        if not start.is_file():
            raise SystemExit(f"--foundation-file: {start} does not exist")
        MODEL_REGISTRY[options.model_key].path = start
        print(f"[uq_compare] starting model: {start}")
    check_seed_count(arms, options.seeds, options.skip_multihead, options.first_member_only)
    if options.first_member_only:
        print(
            f"[uq_compare] rule-3 control (--first-member-only): first member only, seed "
            f"{options.seeds[0]}; "
            + ", ".join(f"{arm} {options.scratch_epochs if arm == SCRATCH_ARM else options.epochs} epochs"
                        for arm in arms)
        )
    if options.mhc_heads < 2:
        raise SystemExit("--mhc-heads must be at least 2")
    if "shallow-nll" in arms and options.shallow_heads < 2:
        raise SystemExit("--shallow-heads must be at least 2")
    if not 0.0 <= options.shallow_warmup_fraction <= 1.0:
        raise SystemExit("--shallow-warmup-fraction must be in [0, 1]")
    if options.shallow_warmup_trainer == "mace" and options.shallow_nll_restart:
        raise SystemExit("--shallow-nll-restart is for the own warm-up; the mace warm-up always restarts")
    if "llpr" in arms and "frozen-probe" not in arms and options.llpr_model is None:
        raise SystemExit("The llpr arm needs the frozen-probe arm or --llpr-model")
    if not 0.0 < options.mhc_overlap <= 1.0:
        raise SystemExit("--mhc-overlap must be in (0, 1]")
    if options.smoke_test:
        print(
            f"Smoke test: {options.smoke_epochs} epochs per frozen arm; checks "
            f"run before evaluation on {options.smoke_frames} test frames"
        )

    train_file = options.train_file.expanduser().resolve()
    valid_file = options.valid_file.expanduser().resolve()
    test_file = options.test_file.expanduser().resolve()
    _ensure_split_files([train_file, valid_file, test_file])
    calibration_file, calibration_uses_validation = resolve_calibration_file(
        options.calibration_file, train_file, valid_file, test_file
    )
    train_frames = _read_frames(train_file)
    valid_frames = _read_frames(valid_file)
    test_frames = _read_frames(test_file)
    calibration_input_frames = (
        valid_frames if calibration_uses_validation else _read_frames(calibration_file)
    )
    print(f"Calibration split: {calibration_file} ({len(calibration_input_frames)} frames)")

    base_dir = options.output_dir.expanduser().resolve()
    run_root = base_dir / options.run_id
    if run_root.exists():
        if not options.overwrite:
            raise FileExistsError(
                f"Run directory already exists: {run_root}. "
                "Use --overwrite or a new --run-id."
            )
        _remove_run_directory(run_root, base_dir)
    run_root.mkdir(parents=True, exist_ok=False)

    include_summaries = list(options.include_summary)
    if not include_summaries:
        previous_summary = (
            base_dir / PREVIOUS_RUN_ID / "evaluation" / "uq_summary.json"
        )
        if previous_summary.is_file():
            include_summaries = [previous_summary]
            print(f"Auto-including previous results: {previous_summary}")
        else:
            print(
                "No previous uq_summary.json found; evaluating only this run's "
                "arms (no committee/snapshot comparison will be merged)"
            )

    mhc_epochs = options.smoke_epochs if options.smoke_test else options.mhc_epochs
    probe_epochs = (
        options.smoke_epochs if options.smoke_test else options.probe_epochs
    )
    shallow_epochs = (
        options.smoke_epochs if options.smoke_test else options.shallow_epochs
    )
    eval_frames = (
        test_frames[: options.smoke_frames] if options.smoke_test else test_frames
    )
    calibration_frames = (
        calibration_input_frames[: options.smoke_frames]
        if options.smoke_test
        else calibration_input_frames
    )

    run_records: list[dict[str, Any]] = []
    methods: dict[str, list[tuple[str, Path, str | None]]] = {}

    for arm in COMMITTEE_ARMS:
        if arm in arms:
            members, records = _train_committee(
                options, run_root, arm, train_frames, train_file, valid_file, test_file
            )
            methods[ENSEMBLE_ARM_METHODS[arm]] = members
            run_records.extend(records)

    if "snapshots" in arms:
        snapshot_name = "warm_snapshots"
        snapshot_dir = run_root / snapshot_name
        schedule = snapshot_schedule(
            options.epochs,
            options.snapshot_count,
            options.snapshot_burn_in_cycles,
            options.snapshot_cycle_epochs,
        )
        print(
            f"[uq_compare] snapshots: {schedule.burn_in_cycles} burn-in + "
            f"{options.snapshot_count} kept cycles of {schedule.cycle_epochs} epochs "
            f"({schedule.total_epochs} epochs); members at epochs "
            f"{list(schedule.member_epochs)}"
        )
        started = time.perf_counter()
        snapshot_final = _run_training(
            options,
            snapshot_name,
            snapshot_dir,
            train_file,
            valid_file,
            test_file,
            options.seeds[0],
            schedule.cycle_epochs,
            epochs=schedule.total_epochs,
        )
        snapshot_paths = _export_snapshot_models(
            snapshot_dir,
            snapshot_name,
            snapshot_final,
            schedule,
        )
        elapsed = time.perf_counter() - started
        _cleanup_checkpoints(snapshot_dir)
        snapshot_members = [(path.stem, path, None) for path in snapshot_paths]
        methods["warm_snapshots"] = snapshot_members
        run_records.append(
            {
                "name": snapshot_name,
                "arm": "snapshots",
                "seconds": elapsed,
                "model": str(snapshot_final),
                "snapshot_models": [str(path) for path in snapshot_paths],
                "cycle_epochs": schedule.cycle_epochs,
                "total_epochs": schedule.total_epochs,
                "burn_in_cycles": schedule.burn_in_cycles,
                "member_epochs": list(schedule.member_epochs),
            }
        )

    if "multihead-bootstrap" in arms and not options.skip_multihead:
        bootstrap_dir = run_root / "multihead_bootstrap_data"
        bootstrap_files = _make_bootstrap_files(
            train_frames,
            bootstrap_dir,
            options.seeds[:MULTIHEAD_SEEDS],
            options.bootstrap_block_size,
        )
        multihead_name = "multihead_bootstrap"
        multihead_dir = run_root / multihead_name
        started = time.perf_counter()
        multihead_model = _run_training(
            options,
            multihead_name,
            multihead_dir,
            train_file,
            valid_file,
            test_file,
            options.seeds[0],
            options.epochs,
            multihead_files=bootstrap_files,
        )
        elapsed = time.perf_counter() - started
        multihead_model_object = torch.load(
            multihead_model, map_location="cpu", weights_only=False
        )
        multihead_export_dir = multihead_dir / "target_head_models"
        multihead_export_dir.mkdir(parents=True, exist_ok=True)
        multihead_members: list[tuple[str, Path, str | None]] = []
        for head_name in bootstrap_files:
            single_head = remove_pt_head(deepcopy(multihead_model_object), head_name)
            head_path = multihead_export_dir / f"{head_name}.model"
            torch.save(single_head, head_path)
            multihead_members.append((head_name, head_path, None))
        _cleanup_checkpoints(multihead_dir)
        methods["multihead_bootstrap"] = multihead_members
        run_records.append(
            {
                "name": multihead_name,
                "arm": "multihead-bootstrap",
                "seconds": elapsed,
                "model": str(multihead_model),
                "target_head_models": [str(member[1]) for member in multihead_members],
                "pt_train_file": options.pt_train_file,
                "pt_samples": options.pt_samples,
            }
        )

    smoke_check: dict[str, Any] = {}
    if "mhc" in arms:
        head_names = [
            MHC_HEAD_TEMPLATE.format(index=index)
            for index in range(options.mhc_heads)
        ]
        if options.mhc_split == "overlapping":
            head_files, split_record = _make_overlapping_head_files(
                train_frames,
                run_root / "mhc_head_data",
                options.mhc_heads,
                options.split_seed,
                fraction=options.mhc_overlap,
                names=head_names,
            )
        else:
            if len(train_frames) // options.mhc_heads < 100:
                print(
                    "[uq_compare] warning: disjoint MHC split gives "
                    f"{len(train_frames) // options.mhc_heads} frames/head; "
                    "overlapping is the appropriate split at this data scale"
                )
            head_files, split_record = _make_disjoint_head_files(
                train_frames,
                run_root / "mhc_head_data",
                options.mhc_heads,
                options.split_seed,
                names=head_names,
            )
        mhc_name = "mhc_frozen_readouts"
        mhc_dir = run_root / mhc_name
        started = time.perf_counter()
        mhc_model = _run_training(
            options,
            mhc_name,
            mhc_dir,
            train_file,
            valid_file,
            test_file,
            options.seeds[0],
            mhc_epochs,
            head_files=head_files,
            freeze=FROZEN_BODY_LAYERS,
            foundation_filter_elements=False,
            epochs=mhc_epochs,
        )
        elapsed = time.perf_counter() - started
        _cleanup_checkpoints(mhc_dir)
        methods["frozen_mhc"] = [
            (head_name, mhc_model, head_name) for head_name in head_names
        ]
        run_records.append(
            {
                "name": mhc_name,
                "arm": "mhc",
                "seconds": elapsed,
                "model": str(mhc_model),
                "heads": head_names,
                "freeze": FROZEN_BODY_LAYERS,
                "foundation_filter_elements": False,
                "epochs": mhc_epochs,
                "head_split": split_record,
            }
        )
        if options.smoke_test:
            smoke_check["head_check"] = _smoke_check_mhc(
                mhc_model, head_names, eval_frames, options
            )
            smoke_check["learning_gate_mhc"] = _learning_gate(
                mhc_dir, mhc_name
            )

    if "frozen-probe" in arms:
        probe_name = "frozen_probe"
        probe_dir = run_root / probe_name
        started = time.perf_counter()
        probe_model = _run_training(
            options,
            probe_name,
            probe_dir,
            train_file,
            valid_file,
            test_file,
            options.seeds[0],
            probe_epochs,
            freeze=FROZEN_BODY_LAYERS,
            foundation_filter_elements=False,
            epochs=probe_epochs,
            warm_start_readout=options.warm_start_readout,
        )
        elapsed = time.perf_counter() - started
        if options.smoke_test:
            smoke_check["learning_gate_probe"] = _learning_gate(
                probe_dir, probe_name
            )
        _cleanup_checkpoints(probe_dir)
        methods["frozen_probe"] = [(probe_name, probe_model, None)]
        run_records.append(
            {
                "name": probe_name,
                "arm": "frozen-probe",
                "seconds": elapsed,
                "model": str(probe_model),
                "freeze": FROZEN_BODY_LAYERS,
                "foundation_filter_elements": False,
                "epochs": probe_epochs,
            }
        )

    if "shallow-nll" in arms:
        shallow_members, shallow_record = _train_shallow_nll_arm(
            options, run_root, train_file, valid_file, test_file, shallow_epochs
        )
        methods["shallow_nll"] = shallow_members
        run_records.append(shallow_record)

    llpr_entry: dict[str, Any] | None = None
    if "llpr" in arms:
        if options.llpr_model is not None:
            llpr_model = options.llpr_model.expanduser().resolve()
            llpr_head = options.llpr_head
        else:
            llpr_model = methods["frozen_probe"][0][1]
            llpr_head = methods["frozen_probe"][0][2]
        llpr_entry = _fit_llpr_arm(
            options,
            run_root,
            llpr_model,
            llpr_head,
            train_frames[: options.smoke_frames] if options.smoke_test else train_frames,
            calibration_frames,
        )
        run_records.append(llpr_entry)

    # Downloads the foundation model if needed: a group without training
    # (zero-shot) never builds a trainer config, and the evaluator loads it from here.
    _ensure_foundation_model(options, train_file, valid_file)
    controls = {record["arm"]: record["control"] for record in run_records if "control" in record}
    _write_arms_manifest(
        run_root,
        methods,
        llpr_entry,
        foundation_model=MODEL_REGISTRY[options.model_key].path,
        controls=controls,
    )

    if not options.skip_evaluation:
        if options.reference_mhc_model is not None:
            reference_model = options.reference_mhc_model.expanduser().resolve()
            if not reference_model.is_file():
                raise FileNotFoundError(f"Reference MHC model not found: {reference_model}")
            reference_heads = [MHC_HEAD_TEMPLATE.format(index=i) for i in range(4)]
            methods["previous_frozen_mhc"] = [
                (name, reference_model, name) for name in reference_heads
            ]
        foundation_config = Mace_TrainerConfig(
            model_key=options.model_key,
            device=options.device,
            dtype=options.dtype,
            hyperparams=_make_hyperparams(options, train_file, valid_file),
            metadata=MaceTrainingMetadata(
                experiment_name="uq_zero_shot_reference", seed=0
            ),
        )
        evaluation_dir = run_root / "evaluation"
        evaluation_dir.mkdir(exist_ok=True)
        methods_to_evaluate: dict[str, list[tuple[str, Path, str | None]]] = {
            "zero_shot": [("foundation", foundation_config.model.path, None)],
        }
        methods_to_evaluate.update(methods)

        summaries = {}
        for method, members in methods_to_evaluate.items():
            if not members:
                continue
            summaries[method] = _evaluate_method(
                method,
                members,
                eval_frames,
                options,
                evaluation_dir,
                calibration_frames=calibration_frames,
            )
        if llpr_entry is not None:
            summaries["llpr"] = _evaluate_llpr(
                "llpr",
                Path(llpr_entry["model"]),
                llpr_entry["head"],
                Path(llpr_entry["covariance_file"]),
                eval_frames,
                options,
                evaluation_dir,
                calibration_frames=calibration_frames,
            )
        for method, summary in _load_prior_summaries(
            include_summaries
        ).items():
            if method in summaries:
                print(f"Not importing {method}: it was evaluated in this run")
                continue
            summaries[method] = summary
        (evaluation_dir / "uq_summary.json").write_text(
            json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8"
        )
        if smoke_check:
            (evaluation_dir / "smoke_check.json").write_text(
                json.dumps(smoke_check, indent=2), encoding="utf-8"
            )

    manifest = {
        "run_id": options.run_id,
        "arms": list(arms),
        "smoke_test": options.smoke_test,
        "train_file": str(train_file),
        "valid_file": str(valid_file),
        "calibration_file": str(calibration_file),
        "calibration_uses_validation": calibration_uses_validation,
        "reference_mhc_model": str(options.reference_mhc_model.resolve()) if options.reference_mhc_model else None,
        "test_file": str(test_file),
        "model_key": options.model_key,
        "device": options.device,
        "dtype": options.dtype,
        "validation": options.validation,
        "llpr_jacobian_chunk": options.llpr_jacobian_chunk,
        "seeds": options.seeds,
        "epochs": options.epochs,
        "scratch_epochs": options.scratch_epochs,
        "scratch_lr": options.scratch_lr,
        "first_member_only": options.first_member_only,
        "weight_decay": options.weight_decay,
        "train_rmse_limit_eV_per_A": _rmse_limit(options),
        "reference_energy_shift_eV_per_atom": options.reference_energy_shift,
        "rule3_controls": controls or None,
        "mhc_epochs": mhc_epochs,
        "probe_epochs": probe_epochs,
        "mhc_heads": options.mhc_heads,
        "shallow_heads": options.shallow_heads,
        "shallow_epochs": shallow_epochs,
        "shallow_warmup_fraction": options.shallow_warmup_fraction,
        "shallow_nll_variance_eps": NLL_VARIANCE_EPS,
        "llpr_max_train_frames": options.llpr_max_train_frames,
        "llpr_energy_weight": options.llpr_energy_weight,
        "llpr_model": str(options.llpr_model) if options.llpr_model else None,
        "frozen_body_layers": FROZEN_BODY_LAYERS,
        "split_seed": options.split_seed,
        "snapshot_count": options.snapshot_count,
        "snapshot_burn_in_cycles": options.snapshot_burn_in_cycles,
        "snapshot_cycle_epochs": options.snapshot_cycle_epochs,
        "bootstrap_block_size": options.bootstrap_block_size,
        "committee_bootstrapped": options.bootstrap_committee,
        "multihead_enabled": "multihead-bootstrap" in arms
        and not options.skip_multihead,
        "include_summary": [str(path) for path in include_summaries],
        "runs": run_records,
    }
    (run_root / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"All runs and results saved under: {run_root}")


if __name__ == "__main__":
    main()
