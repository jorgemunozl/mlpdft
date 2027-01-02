"""Tests for the shallow-NLL and LLPR baselines (CPU, toy models, seconds).

Only ``FoundationReconstructionTest`` touches MACE-OMAT-medium: one forward
and one vector-Jacobian product on an 8-atom LiF cell.  Training the real
model is a GPU procedure (assets/research/methods/baselines.md).
"""

import argparse
import csv
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

warnings.filterwarnings("ignore")

import numpy as np
import torch

from toy_mace import FOUNDATION_MODEL, lif_frames, toy_model

from mace.calculators.mace import MACECalculator

from mlpdft import llpr
from mlpdft.mace_batches import collate, frames_to_data, load_model
from mlpdft.shallow_ensemble import (
    ShallowConfig,
    ensemble_nll,
    gaussian_nll,
    head_forces,
    per_head_mse,
    train_shallow_ensemble,
)


class LLPRLinearAlgebraTest(unittest.TestCase):
    def test_variance_equals_bayesian_linear_regression_posterior(self):
        """For a linear model the LLPR variance is the exact BLR predictive variance."""
        rng = np.random.default_rng(0)
        d, noise2, prior2 = 5, 0.3, 2.0
        # Training outputs grouped in "frames" of 4 outputs: J is (d, 4) per frame.
        jacs = [rng.normal(size=(d, 4)) for _ in range(6)]
        design = np.concatenate([jac.T for jac in jacs])  # (24, d)
        cov = llpr.covariance(jacs)
        np.testing.assert_allclose(cov, design.T @ design, atol=1e-12)
        x_new = rng.normal(size=(d, 7))
        alpha2, varsigma2 = noise2, noise2 / prior2
        llpr_var = alpha2 * llpr.Eigen.of(cov).quad(x_new, varsigma2)
        posterior = np.linalg.inv(design.T @ design / noise2 + np.eye(d) / prior2)
        blr_var = np.einsum("dc,de,ec->c", x_new, posterior, x_new)
        np.testing.assert_allclose(llpr_var, blr_var, rtol=1e-10)

    def test_energy_term_adds_outer_products(self):
        rng = np.random.default_rng(1)
        jacs = [rng.normal(size=(3, 2))]
        feats = [rng.normal(size=3)]
        cov = llpr.covariance(jacs, feats, energy_weight=0.5)
        np.testing.assert_allclose(cov, jacs[0] @ jacs[0].T + 0.5 * np.outer(feats[0], feats[0]))

    def test_calibration_recovers_alpha_and_alpha_is_nll_optimal(self):
        rng = np.random.default_rng(2)
        d = 6
        # Eigenvalues spread over six decades so varsigma^2 is identifiable
        # (with an isotropic C the NLL is flat in varsigma^2).
        basis, _ = np.linalg.qr(rng.normal(size=(d, d)))
        cov = basis @ np.diag(np.logspace(-4, 2, d)) @ basis.T
        eigen = llpr.Eigen.of(cov)
        true_varsigma2 = 1e-1
        true_alpha2 = 0.04
        jacs = [rng.normal(size=(d, 30)) * rng.uniform(0.1, 3.0, size=(1, 30)) for _ in range(400)]
        errors = [rng.normal(size=30) * np.sqrt(true_alpha2 * eigen.quad(j, true_varsigma2)) for j in jacs]
        fit = llpr.fit_calibration(eigen, jacs, errors, grid=np.array([true_varsigma2]))
        self.assertAlmostEqual(fit["alpha2"] / true_alpha2, 1.0, delta=0.03)
        u = np.concatenate([eigen.quad(j, true_varsigma2) for j in jacs])
        e = np.concatenate(errors)
        for factor in (0.8, 1.25):
            self.assertGreater(llpr.gaussian_nll(e, factor * fit["alpha2"] * u), fit["nll"])
        grid_fit = llpr.fit_calibration(eigen, jacs, errors)
        self.assertLess(abs(np.log10(grid_fit["varsigma2"] / true_varsigma2)), 0.5)
        self.assertFalse(grid_fit["at_grid_edge"])

    def test_jacobian_rows_match_analytic_gradient(self):
        positions = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
        matrix = torch.randn(5, 12, dtype=torch.float64)
        outputs = matrix @ positions.reshape(-1) ** 2
        expected = -(matrix * 2 * positions.reshape(1, -1)).detach()
        for chunk in (1, 3):
            got = llpr._jacobian_rows(outputs, positions, chunk=chunk)
            torch.testing.assert_close(got, expected)


class ToyMaceLLPRTest(unittest.TestCase):
    """Feature decomposition on a 3-head ScaleShiftMACE with ZBL pair term."""

    @classmethod
    def setUpClass(cls):
        cls.model = toy_model()
        for parameter in cls.model.parameters():
            parameter.requires_grad_(False)
        cls.frames = lif_frames(3)

    def test_energy_and_forces_are_linear_in_last_layer_features(self):
        for head in self.model.heads:
            spec = llpr.last_layer(self.model, head)
            self.assertEqual(spec.dim, 6 + 4)  # layer-0 scalars + one head's hidden block
            data = frames_to_data(self.model, self.frames[:1], head)[0]
            feats = llpr.frame_features(self.model, spec, data, check=True)
            errors = llpr.reconstruction_errors(feats, spec)
            self.assertLess(errors["max_abs_force_error"], 1e-10)
            self.assertLess(errors["abs_energy_error"], 1e-10)
            self.assertGreater(errors["max_abs_readout_force"], 1e-4)
            # The single-VJP shortcut equals w^T J from the full Jacobian.
            vjp = llpr.frame_features(self.model, spec, data, jacobian=False)
            np.testing.assert_allclose(vjp["wJ"], (spec.weights @ feats["J"]).reshape(-1, 3), atol=1e-12)

    def test_batched_jacobian_rows_match_one_row_passes(self):
        spec = llpr.last_layer(self.model, "h0")
        data = frames_to_data(self.model, self.frames[:1], "h0")[0]
        saved = llpr.JACOBIAN_CHUNK, llpr._BATCHED_ROWS_OK
        try:
            llpr.JACOBIAN_CHUNK, llpr._BATCHED_ROWS_OK = 1, None
            one_row = llpr.frame_features(self.model, spec, data)["J"]
            llpr.JACOBIAN_CHUNK = 4
            checked = llpr.frame_features(self.model, spec, data)["J"]  # runs the self-check
            self.assertIsNotNone(llpr._BATCHED_ROWS_OK)
            llpr._BATCHED_ROWS_OK = True  # force the vmap path whatever its speed here
            batched = llpr.frame_features(self.model, spec, data)["J"]
        finally:
            llpr.JACOBIAN_CHUNK, llpr._BATCHED_ROWS_OK = saved
        np.testing.assert_allclose(checked, one_row, atol=1e-12)
        np.testing.assert_allclose(batched, one_row, atol=1e-10)

    def test_fit_and_predict_give_finite_positive_sigmas(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "toy.model"
            torch.save(self.model, model_path)
            record = llpr.fit_llpr(model_path, "h1", self.frames[:2], self.frames[2:],
                                   Path(tmp) / "cov.npz", log=lambda *_: None)
            self.assertLess(record["max_abs_force_reconstruction_error"], 1e-10)
            self.assertEqual(record["feature_dim"], 10)
            stored = np.load(Path(tmp) / "cov.npz")
            for key in ("covariance", "weights", "varsigma2", "alpha2", "eigenvalues"):
                self.assertIn(key, stored.files)
            sigmas = llpr.predict_force_sigma(model_path, "h1", Path(tmp) / "cov.npz", self.frames)
            self.assertEqual([s.shape for s in sigmas], [(8, 3)] * 3)
            for sigma in sigmas:
                self.assertTrue(np.all(np.isfinite(sigma)) and np.all(sigma > 0))
            # Point predictions agree with MACECalculator for the same head.
            prediction = llpr.predict(model_path, "h1", Path(tmp) / "cov.npz", self.frames[:1])[0]
            atoms = self.frames[0].copy()
            atoms.calc = MACECalculator(model_paths=[str(model_path)], device="cpu",
                                        default_dtype="float64", head="h1")
            np.testing.assert_allclose(prediction["forces"], atoms.get_forces(), atol=1e-10)
            with self.assertRaises(ValueError):
                llpr.predict_force_sigma(model_path, "missing", Path(tmp) / "cov.npz", self.frames)

    def test_evaluator_llpr_branch_returns_forces_sigmas_and_energies(self):
        from mlpdft import uq_evaluate

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "toy.model"
            torch.save(self.model, model_path)
            llpr.fit_llpr(model_path, "h1", self.frames[:2], self.frames[2:], Path(tmp) / "cov.npz",
                          log=lambda *_: None)
            arm = {"kind": "llpr", "model_path": "toy.model", "head": "h1", "covariance": "cov.npz"}
            forces, sigma, members, energy = uq_evaluate.predict(arm, Path(tmp), self.frames, "cpu", "float64")
            self.assertIsNone(members)
            self.assertEqual(forces.shape, (3 * 8, 3))
            self.assertEqual(sigma.shape, (3 * 8, 3))
            self.assertEqual(energy["energy"].shape, (3,))
            self.assertTrue(np.all(np.isfinite(energy["sigma"])) and np.all(energy["sigma"] > 0))
            calc = MACECalculator(model_paths=[str(model_path)], device="cpu", default_dtype="float64", head="h1")
            expected = []
            for atoms in self.frames:
                atoms = atoms.copy()
                atoms.calc = calc
                expected.append(atoms.get_potential_energy())
            np.testing.assert_allclose(energy["energy"], expected, atol=1e-8)


class LLPRFullFineTuneTest(unittest.TestCase):
    """``uq_evaluate --llpr-full-finetune``: LLPR on the committee's first member, on CPU with a toy MACE."""

    def test_fit_on_first_member_evaluate_and_reuse(self):
        from ase.io import write

        from mlpdft import uq_evaluate

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, run = tmp / "data", tmp / "run"
            data.mkdir()
            run.mkdir()
            for seed in (0, 1):  # two committee members: different weights
                (run / f"m{seed}").mkdir()
                torch.save(toy_model(heads=("Default",), seed=seed), run / f"m{seed}" / "m.model")
            sets = {"cal": ("calibration", 4, 1), "test": ("test", 4, 2), "shift": ("shift_state", 4, 3)}
            manifest = {"sets": {}}
            for name, (role, n, seed) in sets.items():
                frames = lif_frames(n, seed=seed)
                for i, a in enumerate(frames):
                    a.info.update({"run": f"{name}{i % 2}", "scf_step": 10 * i})
                write(data / f"{name}.extxyz", frames, format="extxyz")
                manifest["sets"][name] = {"role": role}
            (data / "manifest.json").write_text(json.dumps(manifest))
            write(data / "train_rung.extxyz", lif_frames(3, seed=4), format="extxyz")
            write(data / "uqc_calibration.extxyz", lif_frames(2, seed=5), format="extxyz")
            members = [{"name": f"independent_seed_{s}", "model_path": f"m{s}/m.model", "head": None} for s in (0, 1)]
            (run / "arms_manifest.json").write_text(json.dumps(
                {"arms": {"committee": {"kind": "ensemble", "members": members}}}))
            (run / "experiment_manifest.json").write_text(json.dumps({"split_seed": 7}))

            calls = []
            original_fit = llpr.fit_llpr

            def counting_fit(*args, **kwargs):
                calls.append(kwargs["seed"])
                return original_fit(*args, **kwargs, log=lambda *_: None)

            def run_eval():
                with patch.object(llpr, "fit_llpr", counting_fit):
                    return uq_evaluate.evaluate(run, data, device="cpu", dtype="float64", block_steps=100,
                                                n_boot=5, target=0.9, zero_shot=False, subsets=False,
                                                llpr_full={})

            report = run_eval()
            self.assertEqual(calls, [7])  # the run's split seed, as uq_compare's llpr arm
            arm = report["arms"]["llpr-full"]
            self.assertEqual(arm["variant_of"], "committee")
            self.assertTrue(arm["variant"]["exploratory"])
            self.assertEqual(arm["variant"]["member"], "independent_seed_0")
            self.assertEqual(arm["variant"]["fit"]["n_train_frames"], 3)
            row = arm["sets"]["test"]
            self.assertTrue(np.isfinite(row["point"]["spearman_atom"]))
            self.assertEqual(row["sigma_floor"]["n_nonfinite"], 0)
            self.assertIn("shift_auroc_vs_id", arm["sets"]["shift"])
            saved = np.load(run / "evaluation" / "llpr-full" / "test.npz")
            self.assertTrue(np.all(saved["sigma"] > 0))
            # llpr-full predicts with the first member: its errors are that member's
            member0 = np.load(run / "evaluation" / "committee" / "test.npz")["member_err"][0]
            np.testing.assert_allclose(saved["err"], member0, atol=1e-5)
            self.assertTrue((run / "llpr_full" / "llpr_covariance.npz").is_file())
            run_eval()  # same model and settings: the covariance is reused, not refitted
            self.assertEqual(calls, [7])

    def test_skipped_without_committee_or_frames(self):
        from mlpdft import uq_evaluate

        arms = {"mhc": {"kind": "ensemble", "members": []}}
        out, skipped = uq_evaluate.add_llpr_full(arms, Path("/nonexistent"), device="cpu", dtype="float64")
        self.assertEqual(out, arms)
        self.assertIn("no committee", skipped["llpr-full"])
        committee = {"committee": {"kind": "ensemble", "_base": "/nonexistent",
                                   "members": [{"name": "m", "model_path": "m.model", "head": None}] * 2}}
        out, skipped = uq_evaluate.add_llpr_full(committee, Path("/nonexistent"), device="cpu", dtype="float64")
        self.assertNotIn("llpr-full", out)
        self.assertIn("file not found", skipped["llpr-full"])


class NLLLossTest(unittest.TestCase):
    def test_finite_and_matches_formula(self):
        torch.manual_seed(0)
        pred = torch.randn(4, 10, 3, dtype=torch.float64)
        target = torch.randn(10, 3, dtype=torch.float64)
        loss = ensemble_nll(pred, target, eps=1e-6)
        mean = pred.mean(0)
        var = ((pred - mean) ** 2).mean(0) + 1e-6
        expected = torch.mean(0.5 * (torch.log(var) + (target - mean) ** 2 / var))
        torch.testing.assert_close(loss, expected)
        identical = ensemble_nll(pred[:1].expand(4, -1, -1), target, eps=1e-6)
        self.assertTrue(torch.isfinite(identical))

    def test_gradient_signs(self):
        target = torch.zeros(1, dtype=torch.float64)
        # Mean above the target: loss decreases when the mean moves down.
        offset = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        spread = torch.tensor([-0.1, 0.1], dtype=torch.float64)
        ensemble_nll((offset + spread)[:, None], target).backward()
        self.assertGreater(float(offset.grad), 0.0)
        # Residual^2 (0.25) >> variance (0.01): loss decreases when spread grows.
        scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        ensemble_nll((0.5 + scale * spread)[:, None], target).backward()
        self.assertLess(float(scale.grad), 0.0)
        # Residual^2 << variance: loss decreases when spread shrinks.
        scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        ensemble_nll((0.0 + scale * 10 * spread)[:, None], target).backward()
        self.assertGreater(float(scale.grad), 0.0)

    def test_fixed_variance_reduces_to_scaled_mse(self):
        torch.manual_seed(1)
        mean = torch.randn(20, dtype=torch.float64, requires_grad=True)
        target = torch.randn(20, dtype=torch.float64)
        var = torch.full((20,), 0.3, dtype=torch.float64)
        loss = gaussian_nll(mean, var, target)
        mse = torch.mean((mean - target) ** 2)
        torch.testing.assert_close(loss, 0.5 * mse / 0.3 + 0.5 * torch.log(torch.tensor(0.3, dtype=torch.float64)))
        (grad_nll,) = torch.autograd.grad(loss, mean)
        (grad_mse,) = torch.autograd.grad(0.5 * torch.mean((mean - target) ** 2) / 0.3, mean)
        torch.testing.assert_close(grad_nll, grad_mse)
        pred = torch.randn(3, 5, dtype=torch.float64)
        torch.testing.assert_close(per_head_mse(pred, target[:5]), torch.mean((pred - target[:5]) ** 2))


class ToyShallowEnsembleTest(unittest.TestCase):
    """A few optimiser steps on the toy model: plumbing, not learning."""

    def test_joint_training_updates_only_readouts_and_saves_multihead_model(self):
        model = toy_model(heads=("s0", "s1", "s2"))
        frames = lif_frames(4, seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            init_path, out_path = Path(tmp) / "init.model", Path(tmp) / "out.model"
            torch.save(model, init_path)
            config = ShallowConfig(epochs=2, warmup_fraction=0.5, batch_size=2, patience=None, seed=5)
            record = train_shallow_ensemble(init_path, frames[:3], frames[3:], out_path, config,
                                            log_path=Path(tmp) / "log.jsonl", log=lambda *_: None)
            log = [json.loads(line) for line in (Path(tmp) / "log.jsonl").read_text().splitlines()]
            self.assertEqual([item["phase"] for item in log], ["mse", "nll"])
            self.assertEqual(record["selected_epoch"], 1)
            self.assertEqual(record["optimizer_steps"], 4)
            before = torch.load(init_path, weights_only=False).state_dict()
            after = torch.load(out_path, weights_only=False).state_dict()
            changed = {name for name in before if not torch.equal(before[name], after[name])}
            self.assertTrue(changed)
            self.assertTrue(all(name.startswith("readouts") for name in changed), changed)
            forces = {}
            for head in ("s0", "s1", "s2"):
                calc = MACECalculator(model_paths=[str(out_path)], device="cpu",
                                      default_dtype="float64", head=head)
                self.assertEqual(calc.head, head)
                atoms = frames[0].copy()
                atoms.calc = calc
                forces[head] = atoms.get_forces()
                self.assertTrue(np.all(np.isfinite(forces[head])))
            self.assertGreater(np.abs(forces["s0"] - forces["s1"]).max(), 1e-8)
            trained = load_model(out_path)
            joint = head_forces(trained, collate(frames_to_data(trained, frames[:1], "s0")), 3, training=False)
            for index, head in enumerate(("s0", "s1", "s2")):
                np.testing.assert_allclose(joint[index].detach().numpy(), forces[head], atol=1e-10)


    def test_fixed_budget_keeps_the_last_epoch_and_validates_once(self):
        model = toy_model(heads=("s0", "s1"))
        frames = lif_frames(4, seed=4)
        with tempfile.TemporaryDirectory() as tmp:
            init_path, out_path = Path(tmp) / "init.model", Path(tmp) / "out.model"
            torch.save(model, init_path)
            # patience=1 would stop the legacy mode early; the fixed budget ignores it.
            config = ShallowConfig(epochs=3, warmup_fraction=0.34, batch_size=2, patience=1, seed=5,
                                   validate_each_epoch=False)
            record = train_shallow_ensemble(init_path, frames[:3], frames[3:], out_path, config,
                                            log_path=Path(tmp) / "log.jsonl", log=lambda *_: None)
            log = [json.loads(line) for line in (Path(tmp) / "log.jsonl").read_text().splitlines()]
        self.assertEqual([item["epoch"] for item in log], [0, 1, 2])
        self.assertEqual(["valid_nll" in item for item in log], [False, False, True])
        self.assertEqual(record["selected_epoch"], 2)
        self.assertIn("last epoch", record["selection"])
        self.assertEqual(record["optimizer_steps"], 6)
        self.assertIn("valid_nll", record["final_valid"])


class StackedHeadPassTest(unittest.TestCase):
    """All heads in one model pass give the forces and training of one pass per head."""

    def test_stacked_forces_and_gradients_match_one_pass_per_head(self):
        from mlpdft.shallow_ensemble import head_copies, stacked_head_forces

        model = toy_model(heads=("s0", "s1", "s2"))
        frames = lif_frames(3, seed=7)
        data = frames_to_data(model, frames, "s0")
        chosen = [2, 0]
        n_atoms = sum(len(frames[i]) for i in chosen)
        separate = head_forces(model, collate([data[i] for i in chosen]), 3, training=True)
        stacked = stacked_head_forces(model, head_copies(data, 3), chosen, range(3), "cpu", True, n_atoms)
        np.testing.assert_allclose(stacked.detach().numpy(), separate.detach().numpy(), atol=1e-12)
        weights = torch.randn(separate.shape, generator=torch.Generator().manual_seed(0), dtype=separate.dtype)
        readout = [p for n, p in model.named_parameters() if n.startswith("readouts")]
        grad_separate = torch.autograd.grad((separate * weights).sum(), readout)
        grad_stacked = torch.autograd.grad((stacked * weights).sum(), readout)
        for a, b in zip(grad_separate, grad_stacked):
            np.testing.assert_allclose(b.numpy(), a.numpy(), atol=1e-12)

    def test_training_is_the_same_for_any_heads_per_pass(self):
        frames = lif_frames(5, seed=8)
        states = {}
        for per_pass in (1, 2, None):
            model = toy_model(heads=("s0", "s1", "s2"))
            with tempfile.TemporaryDirectory() as tmp:
                init_path, out_path = Path(tmp) / "init.model", Path(tmp) / "out.model"
                torch.save(model, init_path)
                config = ShallowConfig(epochs=2, warmup_fraction=0.5, batch_size=2, patience=None, seed=5,
                                       validate_each_epoch=False, heads_per_pass=per_pass)
                record = train_shallow_ensemble(init_path, frames[:4], frames[4:], out_path, config,
                                                log=lambda *_: None)
                states[per_pass] = torch.load(out_path, weights_only=False).state_dict()
            self.assertEqual(record["heads_per_pass"], per_pass or 3)
        for per_pass in (2, None):
            for name, value in states[1].items():
                np.testing.assert_allclose(states[per_pass][name].numpy(), value.numpy(), atol=1e-10,
                                           err_msg=f"{name}, {per_pass} heads per pass")

    def test_nll_restart_anneals_the_warm_up_and_restarts_the_nll_phase(self):
        frames = lif_frames(5, seed=8)
        model = toy_model(heads=("s0", "s1", "s2"))
        with tempfile.TemporaryDirectory() as tmp:
            init_path, out_path, log_path = (Path(tmp) / n for n in ("init.model", "out.model", "log.jsonl"))
            torch.save(model, init_path)
            config = ShallowConfig(epochs=4, warmup_fraction=0.5, batch_size=2, patience=None, seed=5, lr=1e-3,
                                   validate_each_epoch=False, nll_restart=True, nll_lr=4e-4, eta_min=1e-6)
            train_shallow_ensemble(init_path, frames[:4], frames[4:], out_path, config,
                                   log_path=log_path, log=lambda *_: None)
            lrs = [json.loads(line)["lr"] for line in log_path.read_text().splitlines()]
        # warm-up: cosine over its 2 epochs, to eta_min; NLL: fresh cosine from 4e-4 over 2 epochs
        np.testing.assert_allclose(lrs, [(1e-3 + 1e-6) / 2, 1e-6, (4e-4 + 1e-6) / 2, 1e-6], rtol=1e-6)

    def test_out_of_memory_in_a_training_step_retries_with_fewer_heads(self):
        import mlpdft.shallow_ensemble as shallow

        frames = lif_frames(5, seed=8)
        states, messages = {}, []
        real_mse, calls = shallow.per_head_mse, {"n": 0}

        def mse_that_fails_once(pred, target):
            calls["n"] += 1
            if calls["n"] == 1:  # as if the stacked step's loss or backward ran out of memory
                raise torch.cuda.OutOfMemoryError("simulated")
            return real_mse(pred, target)

        for per_pass, failing in ((1, False), (None, True)):
            model = toy_model(heads=("s0", "s1", "s2"))
            with tempfile.TemporaryDirectory() as tmp:
                init_path, out_path = Path(tmp) / "init.model", Path(tmp) / "out.model"
                torch.save(model, init_path)
                config = ShallowConfig(epochs=2, warmup_fraction=0.5, batch_size=2, patience=None, seed=5,
                                       validate_each_epoch=False, heads_per_pass=per_pass)
                with patch.object(shallow, "per_head_mse", mse_that_fails_once if failing else real_mse):
                    record = train_shallow_ensemble(init_path, frames[:4], frames[4:], out_path, config,
                                                    log=messages.append)
                states[per_pass] = torch.load(out_path, weights_only=False).state_dict()
        self.assertTrue(any("out of memory: 1 head(s) per pass" in m for m in messages), messages)
        self.assertEqual(record["optimizer_steps"], 4)
        for name, value in states[1].items():
            np.testing.assert_allclose(states[None][name].numpy(), value.numpy(), atol=1e-10, err_msg=name)


@unittest.skipUnless(os.path.isfile(FOUNDATION_MODEL), "foundation model not available")
class FoundationReconstructionTest(unittest.TestCase):
    """One forward + one VJP of MACE-OMAT-medium on an 8-atom LiF cell (~2 s)."""

    def test_wT_J_reproduces_foundation_forces(self):
        model = load_model(FOUNDATION_MODEL)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        spec = llpr.last_layer(model, None)
        self.assertEqual(spec.dim, 128 + 16)
        data = frames_to_data(model, lif_frames(1), spec.head)[0]
        errors = llpr.reconstruction_errors(
            llpr.frame_features(model, spec, data, jacobian=False), spec)
        print(f"\n[foundation] d={spec.dim} {errors}")
        self.assertLess(errors["max_abs_force_error"], 1e-6)
        self.assertLess(errors["abs_energy_error"], 1e-6)


class RunnerIntegrationTest(unittest.TestCase):
    def test_arms_manifest_uses_relative_paths(self):
        from mlpdft.uq_compare import _write_arms_manifest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "shallow_nll" / "models" / "shallow_nll.model"
            methods = {
                "shallow_nll": [("shallow_head_0", model, "shallow_head_0"),
                                ("shallow_head_1", model, "shallow_head_1")],
                "frozen_probe": [("frozen_probe", root / "frozen_probe" / "models" / "frozen_probe.model", None)],
            }
            entry = {"model": str(root / "frozen_probe" / "models" / "frozen_probe.model"), "head": None,
                     "covariance_file": str(root / "llpr" / "llpr_covariance.npz")}
            manifest = json.loads(_write_arms_manifest(root, methods, entry).read_text())
        arms = manifest["arms"]
        self.assertEqual(sorted(arms), ["frozen-probe", "llpr", "shallow-nll"])
        self.assertEqual(arms["shallow-nll"]["members"][1],
                         {"name": "shallow_head_1", "model_path": "shallow_nll/models/shallow_nll.model",
                          "head": "shallow_head_1"})
        self.assertEqual(arms["llpr"]["covariance"], "llpr/llpr_covariance.npz")
        self.assertIsNone(arms["frozen-probe"]["members"][0]["head"])

    def test_llpr_evaluation_writes_the_ensemble_formats(self):
        from mlpdft.uq_compare import _evaluate_llpr, _evaluate_method

        test, cal = lif_frames(4, seed=7), lif_frames(3, seed=8)
        rng = np.random.default_rng(0)

        def fake_predict(model_path, head, cov, frames, device, dtype):
            return [{"energy": -20.0 + rng.normal(), "forces": rng.normal(size=(len(a), 3)),
                     "force_sigma": rng.uniform(0.1, 0.5, size=(len(a), 3)),
                     "energy_sigma": float(rng.uniform(0.01, 0.1))} for a in frames]

        class FakeCalculator:
            def __init__(self, **kwargs):
                self.offset = 0.1 if kwargs.get("head") == "b" else 0.0

            def get_potential_energy(self, atoms, force_consistent=False):
                return -20.0 + self.offset

            def get_forces(self, atoms):
                return np.full((len(atoms), 3), self.offset)

        opts = argparse.Namespace(device="cpu", dtype="float64")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch("mlpdft.uq_compare.llpr_lib.predict", fake_predict):
                summary = _evaluate_llpr("llpr", Path("m"), None, Path("c"), test, opts, out, calibration_frames=cal)
            with patch("mlpdft.uq_compare.MACECalculator", FakeCalculator):
                reference = _evaluate_method("ens", [("a", Path("m"), "a"), ("b", Path("m"), "b")],
                                             test, opts, out, calibration_frames=cal)
            for key in ("overall", "by_group", "calibration", "member_accuracy", "atom_level_file"):
                self.assertIn(key, summary)
            self.assertEqual(set(summary["overall"]), set(reference["overall"]))
            self.assertIsNotNone(summary["overall"]["rll_force"])
            self.assertIsNotNone(summary["overall"]["low_uncertainty_risk_coverage_force_rmse"])
            npz, ref_npz = np.load(out / "llpr_atom_level.npz"), np.load(out / "ens_atom_level.npz")
            self.assertEqual(sorted(npz.files), sorted(ref_npz.files))
            with open(out / "llpr_predictions.csv") as a, open(out / "ens_predictions.csv") as b:
                self.assertEqual(next(csv.reader(a)), next(csv.reader(b)))


class EndValidationModeTest(unittest.TestCase):
    """MACE configuration of the fixed-budget mode (MACE itself is mocked)."""

    def _train(self, validation, epochs, scheduler_t0, freeze=None, reinit=False):
        from types import SimpleNamespace

        from ase.io import write

        import mlpdft.uq_compare as uc

        captured = {}

        def fake_run(args):
            captured["args"] = args
            captured["active"] = None if uc._ACTIVE_CHECKPOINT_EPOCHS is None else set(uc._ACTIVE_CHECKPOINT_EPOCHS)
            captured["checkpoints_dir_exists"] = Path(args.checkpoints_dir).is_dir()
            captured["run_config"] = json.loads((Path(args.work_dir) / "run_config.json").read_text())
            Path(args.model_dir).mkdir(parents=True, exist_ok=True)
            (Path(args.model_dir) / f"{args.name}.model").write_text("model")
            Path(args.results_dir).mkdir()
            (Path(args.results_dir) / f"{args.name}_run-1_train.txt").write_text(
                '{"loss": 2e-6, "mode": "opt", "epoch": 0}\n{"loss": 4.5e-7, "mode": "opt", "epoch": 1}\n')

        class FakeConfig:
            def __init__(self, model_key, device, dtype, hyperparams, metadata):
                self.model = SimpleNamespace(path=Path("/foundation.model"))
                self.device, self.dtype, self.hyperparams, self.metadata = device, dtype, hyperparams, metadata

            def write_config_train(self):
                pass

        options = argparse.Namespace(
            forces_weight=None, energy_weight=None, learning_rate=None, patience=None, epochs=epochs,
            validation=validation, dtype="float32", device="cpu", model_key="mace_omat_medium",
            num_workers=0, batch_size=16, valid_batch_size=16, pt_train_file=None)
        with tempfile.TemporaryDirectory() as tmp, patch.object(uc, "run", fake_run), \
                patch.object(uc, "Mace_TrainerConfig", FakeConfig):
            paths = []
            for name in ("train", "valid", "test"):
                path = Path(tmp) / f"{name}.extxyz"
                write(path, lif_frames(2), format="extxyz")
                paths.append(path)
            uc._run_training(options, "job", Path(tmp) / "job", *paths, seed=1, scheduler_t0=scheduler_t0,
                             freeze=freeze, epochs=epochs if freeze else None, reinit_readout=reinit)
            check = Path(tmp) / "job" / "training_check.json"
            self.assertEqual(check.is_file(), freeze is None)  # the training check is for full fine-tunes
            if freeze is None:
                self.assertAlmostEqual(json.loads(check.read_text())["train_force_rmse"], (2 * 4.5e-7) ** 0.5)
        self.assertTrue(captured["checkpoints_dir_exists"])  # MACE saves the final model there
        self.assertEqual(captured["run_config"]["reinit_readout"], reinit)
        return captured["args"], captured["active"]

    def test_reinit_readout_turns_off_the_foundation_readout_copy(self):
        args, _ = self._train("end", epochs=5, scheduler_t0=5, reinit=True)
        self.assertFalse(args.foundation_filter_elements)  # MACE then keeps the seeded random readout
        self.assertTrue(args._uq_reinit_readout)
        self.assertFalse(args._uq_frozen_body)
        args, _ = self._train("end", epochs=5, scheduler_t0=5)  # the committee keeps MACE's default copy
        self.assertTrue(args.foundation_filter_elements)
        self.assertFalse(args._uq_reinit_readout)

    def test_fixed_budget_validates_and_saves_only_the_last_epoch(self):
        args, active = self._train("end", epochs=5, scheduler_t0=5, freeze=6)
        self.assertEqual((args.eval_interval, args.patience), (4, 6))
        self.assertTrue(args.save_all_checkpoints)
        self.assertEqual(active, {4})
        self.assertEqual(args.default_dtype, "float32")

    def test_fixed_budget_snapshot_run_keeps_every_cycle_end(self):
        args, active = self._train("end", epochs=6, scheduler_t0=2)
        self.assertEqual((args.eval_interval, args.patience), (1, 7))
        self.assertTrue(args.save_all_checkpoints)
        self.assertEqual(active, {1, 3, 5})

    def test_snapshot_export_skips_the_burn_in_cycle(self):
        import mlpdft.uq_compare as uc
        from mlpdft.snapshot_schedule import snapshot_schedule

        schedule = snapshot_schedule(51, 3, burn_in_cycles=1)
        model = toy_model(heads=("h0",))
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "checkpoints").mkdir()
            final = run_dir / "final.model"
            torch.save(model, final)
            for epoch in (16, 33, 50, 67):  # every cycle end of a 4 x 17 run
                torch.save({"model": model.state_dict()}, run_dir / "checkpoints" / f"snap_run-1_epoch-{epoch}.pt")
            paths = uc._export_snapshot_models(run_dir, "snap", final, schedule)
            self.assertEqual([p.name for p in paths],
                             ["snap_epoch_33.model", "snap_epoch_50.model", "snap_epoch_67.model"])
            (run_dir / "checkpoints" / "snap_run-1_epoch-67.pt").unlink()
            for path in paths:
                path.unlink()
            with self.assertRaises(FileNotFoundError):  # never falls back to the burn-in member
                uc._export_snapshot_models(run_dir, "snap", final, snapshot_schedule(51, 3, burn_in_cycles=2))

    def test_legacy_mode_is_unchanged(self):
        args, active = self._train("epoch", epochs=5, scheduler_t0=5, freeze=6)
        self.assertEqual((args.eval_interval, args.patience), (1, 50))
        self.assertFalse(args.save_all_checkpoints)
        self.assertIsNone(active)

    def test_epoch_timing_line(self):
        import contextlib
        import io
        from types import SimpleNamespace

        import mlpdft.uq_compare as uc
        from mlpdft import timing

        loader = SimpleNamespace(dataset=list(range(7)))
        buffer = io.StringIO()
        with patch.object(uc, "_original_train_one_epoch", lambda **kwargs: None), \
                contextlib.redirect_stdout(buffer):
            uc._checked_train_one_epoch(data_loader=loader, epoch=2, optimizer=SimpleNamespace(param_groups=[]))
        record = timing.parse(buffer.getvalue().splitlines())[0]
        self.assertEqual((record["kind"], record["epoch"], record["samples"]), ("mace_epoch", 2, 7))
        self.assertGreaterEqual(record["seconds"], 0.0)



class DtypeCastTests(unittest.TestCase):
    def test_configured_model_is_cast_to_the_run_dtype(self):
        import mlpdft.uq_compare as uc

        model = toy_model(heads=("h0",))  # float64, like the MACE-OMAT file
        frozen = next(model.parameters())
        frozen.requires_grad_(False)
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            out = uc._cast_to_default_dtype(model)
        finally:
            torch.set_default_dtype(previous)
        self.assertIs(out, model)
        dtypes = {t.dtype for t in [*model.parameters(), *model.buffers()] if t.is_floating_point()}
        self.assertEqual(dtypes, {torch.float32})
        self.assertFalse(next(model.parameters()).requires_grad)  # frozen tensors stay frozen
        self.assertTrue(any(p.requires_grad for p in model.parameters()))

class ReinitCommitteeTests(unittest.TestCase):
    """The committee-reinit arm: foundation body, readout from each member's seed."""

    def test_readout_check_accepts_a_random_readout_and_rejects_a_copied_one(self):
        from copy import deepcopy

        import mlpdft.uq_compare as uc

        foundation = toy_model(heads=("Default",), seed=0)
        member_a, member_b = deepcopy(foundation), deepcopy(foundation)
        for seed, member in ((1, member_a), (2, member_b)):
            generator = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for parameter in member.readouts.parameters():
                    parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype))
        with tempfile.TemporaryDirectory() as tmp:
            record = uc._check_reinitialised_readout(member_a, foundation, Path(tmp), seed=1)
            written = json.loads((Path(tmp) / "initial_readout.json").read_text())
        self.assertEqual(written, record)
        self.assertNotEqual(record["readout_sha256"], record["foundation_readout_sha256"])
        self.assertNotEqual(uc._readout_fingerprint(member_a), uc._readout_fingerprint(member_b))
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "copied"):
            uc._check_reinitialised_readout(deepcopy(foundation), foundation, Path(tmp), seed=1)
        body_changed = deepcopy(member_a)
        with torch.no_grad():
            body_changed.products[0].linear.weight.add_(1.0)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "foundation mismatch"):
            uc._check_reinitialised_readout(body_changed, foundation, Path(tmp), seed=1)

    def _committee(self, arm, fingerprints):
        from ase.io import read, write

        import mlpdft.uq_compare as uc

        calls = []

        def fake_run_training(options, name, run_dir, train_file, *rest, reinit_readout=False, **kwargs):
            calls.append((name, Path(train_file).read_text(), reinit_readout))
            run_dir.mkdir(parents=True)
            if reinit_readout:
                (run_dir / "initial_readout.json").write_text(
                    json.dumps({"readout_sha256": fingerprints[len(calls) - 1]}))
            return run_dir / f"{name}.model"

        options = argparse.Namespace(seeds=[123, 124, 125], bootstrap_committee=True, bootstrap_block_size=2,
                                     epochs=51)
        with tempfile.TemporaryDirectory() as tmp, patch.object(uc, "_run_training", fake_run_training):
            frames = lif_frames(6)
            paths = []
            for name in ("train", "valid", "test"):
                write(Path(tmp) / f"{name}.extxyz", frames, format="extxyz")
                paths.append(Path(tmp) / f"{name}.extxyz")
            members, records = uc._train_committee(options, Path(tmp) / "run", arm, frames, *paths)
        return members, records, calls

    def test_both_committees_draw_the_same_bootstraps_and_differ_only_in_the_readout(self):
        members, records, base = self._committee("committee", ["x", "y", "z"])
        reinit_members, reinit_records, reinit = self._committee("committee-reinit", ["a", "b", "c"])
        self.assertEqual([m[0] for m in members], ["independent_seed_123", "independent_seed_124",
                                                   "independent_seed_125"])
        self.assertEqual([m[0] for m in reinit_members], ["reinit_seed_123", "reinit_seed_124", "reinit_seed_125"])
        self.assertEqual([c[1] for c in base], [c[1] for c in reinit])  # identical bootstrap draws
        self.assertEqual(len({c[1] for c in base}), 3)  # one draw per seed
        self.assertEqual(([c[2] for c in base], [c[2] for c in reinit]), ([False] * 3, [True] * 3))
        self.assertEqual({r["arm"] for r in reinit_records}, {"committee-reinit"})
        self.assertEqual([r["initial_readout_sha256"] for r in reinit_records], ["a", "b", "c"])
        self.assertEqual({r["readout_init"] for r in records}, {"foundation"})

    def test_members_with_the_same_initial_readout_are_refused(self):
        with self.assertRaisesRegex(RuntimeError, "same readout"):
            self._committee("committee-reinit", ["a", "a", "c"])

    def test_the_arm_is_known_and_has_its_own_method(self):
        import mlpdft.uq_compare as uc

        self.assertEqual(uc.parse_arms("committee,committee-reinit"), ("committee", "committee-reinit"))
        self.assertEqual(uc.ENSEMBLE_ARM_METHODS["committee-reinit"], "reinit_committee")


class ForceFirstCommitteeTests(unittest.TestCase):
    """committee-forcefirst: a force-only frozen-body phase 1, then committee-reinit's fine-tune."""

    def test_each_member_runs_the_probe_recipe_then_fine_tunes_from_it(self):
        from ase.io import write

        import mlpdft.uq_compare as uc

        calls = []

        def fake_run_training(options, name, run_dir, train_file, valid_file, test_file, seed, scheduler_t0,
                              reinit_readout=False, readout_from=None, freeze=None,
                              foundation_filter_elements=None, epochs=None, **kwargs):
            calls.append({"name": name, "data": Path(train_file).read_text(), "seed": seed, "t0": scheduler_t0,
                          "freeze": freeze, "filter": foundation_filter_elements, "epochs": epochs,
                          "reinit": reinit_readout, "from": Path(readout_from).name if readout_from else None})
            run_dir.mkdir(parents=True)
            if reinit_readout:
                (run_dir / "initial_readout.json").write_text(json.dumps({"readout_sha256": f"r{seed}"}))
            if readout_from:
                (run_dir / "force_first_readout.json").write_text(json.dumps({"readout_sha256": f"p{seed}"}))
            return run_dir / f"{name}.model"

        options = argparse.Namespace(seeds=[123, 124, 125], bootstrap_committee=True, bootstrap_block_size=2,
                                     epochs=51, probe_epochs=60, smoke_test=False)
        with tempfile.TemporaryDirectory() as tmp, patch.object(uc, "_run_training", fake_run_training):
            paths = []
            for name in ("train", "valid", "test"):
                write(Path(tmp) / f"{name}.extxyz", lif_frames(6), format="extxyz")
                paths.append(Path(tmp) / f"{name}.extxyz")
            members, records = uc._train_committee(options, Path(tmp) / "run", "committee-forcefirst",
                                                   lif_frames(6), *paths)
        self.assertEqual([c["name"] for c in calls],
                         ["forcefirst_probe_seed_123", "forcefirst_seed_123", "forcefirst_probe_seed_124",
                          "forcefirst_seed_124", "forcefirst_probe_seed_125", "forcefirst_seed_125"])
        for probe, member in zip(calls[0::2], calls[1::2]):
            self.assertEqual((probe["freeze"], probe["filter"], probe["epochs"], probe["t0"], probe["reinit"]),
                             (6, False, 60, 60, False))
            self.assertEqual((member["freeze"], member["epochs"], member["t0"], member["reinit"]),
                             (None, None, 51, True))
            self.assertEqual(member["from"], f"{probe['name']}.model")
            self.assertEqual(probe["data"], member["data"])  # both phases on the member's bootstrap
        self.assertEqual(len({c["data"] for c in calls}), 3)
        self.assertEqual([m[0] for m in members], ["forcefirst_seed_123", "forcefirst_seed_124", "forcefirst_seed_125"])
        self.assertEqual([r["phase1_readout_sha256"] for r in records], ["p123", "p124", "p125"])
        self.assertEqual({r["phase1"]["epochs"] for r in records}, {60})
        self.assertEqual(uc.ENSEMBLE_ARM_METHODS["committee-forcefirst"], "forcefirst_committee")
        self.assertEqual(uc.parse_arms("committee-forcefirst"), ("committee-forcefirst",))

    def test_readout_from_requires_a_reinitialised_readout(self):
        import mlpdft.uq_compare as uc

        with self.assertRaisesRegex(ValueError, "reinit_readout"):
            uc._run_training(argparse.Namespace(), "x", Path("/nonexistent"), Path("a"), Path("b"), Path("c"),
                             seed=1, scheduler_t0=1, readout_from=Path("p.model"))

    def test_phase1_readout_is_copied_and_any_other_difference_is_refused(self):
        from copy import deepcopy

        import mlpdft.uq_compare as uc

        configured = toy_model(heads=("Default",), seed=0)
        phase1 = deepcopy(configured)
        with torch.no_grad():
            for parameter in phase1.readouts.parameters():
                parameter.add_(0.5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phase1.model"
            torch.save(phase1, path)
            record = uc._load_force_first_readout(configured, path, Path(tmp))
            for key, value in phase1.state_dict().items():
                self.assertTrue(torch.equal(configured.state_dict()[key], value), key)
            self.assertTrue(any(k.startswith("readouts.") for k in record["copied"]))
            self.assertTrue((Path(tmp) / "force_first_readout.json").exists())
            body_changed = deepcopy(phase1)
            with torch.no_grad():
                body_changed.products[0].linear.weight.add_(1.0)
            torch.save(body_changed, path)
            with self.assertRaisesRegex(RuntimeError, "differs from the phase-1 model"):
                uc._load_force_first_readout(toy_model(heads=("Default",), seed=0), path, Path(tmp))

    def test_phase1_distance_transform_is_copied(self):
        # MACE leaves the Agnesi transform at ASE's defaults; the frozen-body
        # phase 1 has the foundation's radii, which differ for Z = 97-118.
        from copy import deepcopy

        import mlpdft.uq_compare as uc

        configured = toy_model(heads=("Default",), seed=0, distance_transform="Agnesi")
        phase1 = deepcopy(configured)
        key = "radial_embedding.distance_transform.covalent_radii"
        with torch.no_grad():
            phase1.radial_embedding.distance_transform.covalent_radii[97:] = 0.2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phase1.model"
            torch.save(phase1, path)
            record = uc._load_force_first_readout(configured, path, Path(tmp))
            self.assertIn(key, record["copied"])
            self.assertTrue(torch.equal(configured.state_dict()[key], phase1.state_dict()[key]))


class ShallowWarmupTrainerTests(unittest.TestCase):
    def _arm(self, trainer, epochs=90, fraction=0.6667, nll_lr=5e-4):
        from ase.io import write

        import mlpdft.uq_compare as uc

        calls, configs = [], []

        def fake_run_training(options, name, run_dir, train_file, valid_file, test_file, seed, scheduler_t0,
                              head_files=None, epochs=None, **kwargs):
            optimises = uc.mace_run_train.tools.train is not None and \
                getattr(uc.mace_run_train.tools.train, "__name__", "") != "<lambda>"
            calls.append({"name": name, "dir": run_dir.name, "t0": scheduler_t0, "epochs": epochs,
                          "heads": sorted(head_files), "same_data": len(set(head_files.values())) == 1,
                          "optimises": optimises})
            run_dir.mkdir(parents=True)
            return run_dir / f"{name}.model"

        def fake_train(init_model, train_frames, valid_frames, out_path, config, **kwargs):
            configs.append((Path(init_model).name, config))
            return {"model": str(out_path)}

        options = argparse.Namespace(shallow_heads=4, shallow_warmup_fraction=fraction, learning_rate=None,
                                     batch_size=16, shallow_patience=0, seeds=[123], validation="end",
                                     shallow_heads_per_pass=0, shallow_nll_restart=trainer == "own",
                                     shallow_nll_lr=nll_lr, shallow_warmup_trainer=trainer, device="cpu",
                                     dtype="float32")
        with tempfile.TemporaryDirectory() as tmp, patch.object(uc, "_run_training", fake_run_training), \
                patch.object(uc, "train_shallow_ensemble", fake_train):
            paths = []
            for name in ("train", "valid", "test"):
                write(Path(tmp) / f"{name}.extxyz", lif_frames(2), format="extxyz")
                paths.append(Path(tmp) / f"{name}.extxyz")
            heads, record = uc._train_shallow_nll_arm(options, Path(tmp) / "run", *paths, epochs)
        return calls, configs, heads, record

    def test_mace_warm_up_trains_every_head_on_every_frame_then_hands_over_the_nll_phase(self):
        calls, configs, heads, record = self._arm("mace")
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual((call["name"], call["dir"]), ("shallow_nll_warmup", "shallow_nll_warmup"))
        self.assertEqual((call["t0"], call["epochs"]), (60, 60))  # cosine over the warm-up alone
        self.assertTrue(call["optimises"])  # MACE's own loop runs
        self.assertTrue(call["same_data"])
        self.assertEqual(len(call["heads"]), 4)
        init, config = configs[0]
        self.assertEqual(init, "shallow_nll_warmup.model")
        self.assertEqual((config.epochs, config.warmup_epochs, config.lr, config.nll_restart), (30, 0, 5e-4, False))
        self.assertEqual(record["warmup"]["trainer"], "mace")
        self.assertEqual(record["warmup"]["epochs"], 60)
        self.assertEqual([h[0] for h in heads], [f"shallow_head_{i}" for i in range(4)])

    def test_own_warm_up_is_unchanged(self):
        calls, configs, _, record = self._arm("own")
        self.assertEqual((calls[0]["name"], calls[0]["dir"], calls[0]["optimises"]), ("shallow_nll_init", "init", False))
        config = configs[0][1]
        self.assertEqual((config.epochs, config.warmup_epochs, config.lr, config.nll_restart), (90, 60, 1e-3, True))
        self.assertEqual(record["warmup"], {"trainer": "own"})

    def test_mace_warm_up_needs_both_phases(self):
        with self.assertRaises(SystemExit):
            self._arm("mace", epochs=10, fraction=1.0)


class SeedResolutionTests(unittest.TestCase):
    def test_split_seed_follows_the_seed_set_unless_given(self):
        import mlpdft.uq_compare as uc

        options = argparse.Namespace(seeds="223,224,225", split_seed=None)
        uc.resolve_seeds(options)
        self.assertEqual((options.seeds, options.split_seed), ([223, 224, 225], 223))
        options = argparse.Namespace(seeds="123,124,125", split_seed=20251027)
        uc.resolve_seeds(options)
        self.assertEqual(options.split_seed, 20251027)

if __name__ == "__main__":
    unittest.main()
